# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for PyExecutor request handling functionality.

This module tests the request handling logic that was moved from ExecutorRequestQueue
to PyExecutor, including:
- _handle_special_queue_items method
- canceled_req_ids management
- waiting_queue management
- is_shutdown state management
- expected_num_active_requests tracking
- Event-loop crash propagation to await_responses callers (nvbug 6038228)
"""

import gc
import math
import threading
import time
import types
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from pkgutil import resolve_name
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch
from _torch.disaggregation.fake_dist import FakeDistGroup
from _torch.pyexecutor.executor_test_utils import make_partial_executor
from _torch.pyexecutor.llm_request_factory import make_llm_request
from engine_test_utils import DummyModel
from test_common.host_cache_manager import make_host_cache_manager
from test_common.interface_checks import mock_target, verify_instance
from test_common.llm_request_stubs import make_llm_request_mock, make_llm_request_stub
from torch.multiprocessing.reductions import StorageWeakRef
from transformers import PretrainedConfig

from tensorrt_llm._torch import models as torch_models
from tensorrt_llm._torch.disaggregation.kv_cache_transceiver import GenTransferStatus
from tensorrt_llm._torch.disaggregation.orchestration.admission import (
    DisaggTransferAdmissionController,
)
from tensorrt_llm._torch.disaggregation.orchestration.coordinator import DisaggTransferCoordinator
from tensorrt_llm._torch.disaggregation.orchestration.interfaces import ExecutorEffects
from tensorrt_llm._torch.distributed.communicator import Distributed, ReduceOp
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor.engine.runners.encoder_decoder import EncoderDecoderRunner
from tensorrt_llm._torch.pyexecutor.engine.runners.interface import ScheduledModelRunner
from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
    SHUTDOWN_REQUEST_ID,
    RequestQueueItem,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache_load import KvLoadTracker
from tensorrt_llm._torch.pyexecutor.llm_request import (
    ExecutorRequest,
    LlmRequest,
    LlmRequestState,
    LlmResponse,
    LlmResult,
    PyResult,
    SamplingConfig,
    SequenceGroupState,
)
from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
from tensorrt_llm._torch.pyexecutor.py_executor import (
    _GPU_MEM_USAGE_REFRESH_INTERVAL_S,
    ATTENTION_DP_DUMMY_REQUEST_ID,
    BatchState,
    BatchStatePP,
    EncoderStepResult,
    PyExecutor,
    _ADPForwardIntent,
    _GpuMemUsageSampler,
)
from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    KVCacheManager,
    NoFreeSlotsError,
    ResourceManagerType,
)
from tensorrt_llm._torch.pyexecutor.sampler.sampler import NONFINITE_LOGITS_ERROR, SampleState
from tensorrt_llm._torch.pyexecutor.scheduler import (
    FCFSWaitingQueue,
    KVCacheV2Scheduler,
    RequestScheduler,
    ScheduledRequests,
    SchedulerOutput,
    SerializableSchedulerOutput,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import (
    PyMicroBatchScheduler,
    split_encoder_from_decoder_context_requests,
)
from tensorrt_llm.bindings.executor import KvCacheRetentionConfig, RequestType
from tensorrt_llm.bindings.internal.batch_manager import LlmRequestType
from tensorrt_llm.executor.base_worker import AwaitResponseHelper, BaseWorker
from tensorrt_llm.llmapi import DisaggScheduleStyle
from tensorrt_llm.llmapi.llm_args import (
    EncodeCudaGraphConfig,
    KvCacheConfig,
    MTPDecodingConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import CpType, Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import OutOfPagesError

pytestmark = pytest.mark.cpu_only


def _forward_step_executor(
    engine: Mock, *, enable_spec_decode: bool = False, runtime_draft_len: int = 0
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        model_engine=engine,
        enable_attention_dp=False,
        kv_connector_manager=None,
        resource_manager=object(),
        iter_counter=0,
        is_warmup=False,
        enable_spec_decode=enable_spec_decode,
        runtime_draft_len=runtime_draft_len,
        sampler=Mock(get_cache_indirection=Mock(return_value=object())),
        execution_stream=Mock(),
        _loop_on_execution_stream=False,
        _is_kv_manager_v2=False,
        _iter_adp_dummy_ctx_tokens=0,
        _iter_adp_dummy_gen_tokens=0,
        _compute_adp_dummy_tokens=PyExecutor._compute_adp_dummy_tokens,
        _maybe_record_hang_diagnostic_phase=Mock(),
        _attach_encoder_output_to_execution_stream=Mock(),
        _mark_cross_kv_projection_consumed=Mock(),
        _kv_connector_wait_for_save=Mock(),
        _stream_ordering_events=(Mock(), Mock()),
        _handle_errors=Mock(),
        _finish_inforward_snapshots=False,
        _on_context_chunk_end=None,
        kv_cache_manager=Mock(),
    )


def _run_forward_step(executor, batch, new_tensors=None, *, microbatch_id=None):
    with (
        patch(
            "tensorrt_llm._torch.pyexecutor.py_executor.current_cuda_stream", return_value=Mock()
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor.py_executor.CudaStreamScope", return_value=nullcontext()
        ),
        patch("tensorrt_llm._torch.pyexecutor.py_executor.ExpertStatistic.set_iter"),
    ):
        return PyExecutor._forward_step(executor, batch, new_tensors, microbatch_id=microbatch_id)


@pytest.mark.usefixtures("host_completion_mode")
def test_intermediate_pp_records_blocking_sampler_event_before_host_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the actual intermediate-PP producer and SamplerEvent host wait.

    CUDA work is substituted here; GPU ordering/liveness validation remains
    separate. The factory arguments catch an ordinary-event regression.
    """
    from tensorrt_llm._torch.pyexecutor.sampler import SampleState

    operations = []
    event = Mock()
    event.record.side_effect = lambda: operations.append("record")
    event.synchronize.side_effect = lambda: operations.append("host-wait")
    factory = Mock(side_effect=lambda **kwargs: operations.append(("event", kwargs)) or event)
    monkeypatch.setattr(torch.cuda, "Event", factory)
    context_request, generation_request = object(), object()
    batch = types.SimpleNamespace(
        context_requests_last_chunk=[context_request], generation_requests=[generation_request]
    )
    start, end = object(), object()
    perf = Mock(record_perf_events=Mock(return_value=nullcontext()))
    executor = types.SimpleNamespace(
        perf_manager=perf,
        _forward_step=Mock(
            side_effect=lambda value, *, microbatch_id=None: operations.append("forward")
        ),
        _update_request_states=Mock(side_effect=lambda value: operations.append("update")),
        sampler=types.SimpleNamespace(SampleState=SampleState),
        runtime_draft_len=0,
    )

    state = PyExecutor._forward_step_inter_pp(executor, batch, start, end)

    factory.assert_called_once_with(blocking=True)
    perf.record_perf_events.assert_called_once_with(start, end)
    executor._forward_step.assert_called_once_with(batch, microbatch_id=None)
    executor._update_request_states.assert_called_once_with(batch)
    event.record.assert_called_once_with()
    event.synchronize.assert_not_called()
    assert state.requests == [context_request, generation_request]
    assert state.runtime_draft_len == 0
    assert operations == ["forward", ("event", {"blocking": True}), "record", "update"]

    # The PP loop performs this exact wrapper wait before relaying a batch;
    # do not substitute a GPU stream wait for its host completion contract.
    state.sampler_event.synchronize()
    event.synchronize.assert_called_once_with()
    assert operations[-1] == "host-wait"


@pytest.mark.parametrize(
    ("shutdown_method", "releases_model_owned_graphs", "legacy"),
    [
        ("shutdown", True, False),
        ("release_resources", False, False),
        ("release_resources", False, True),
    ],
)
def test_shutdown_graph_lifecycle(
    shutdown_method: str, releases_model_owned_graphs: bool, legacy: bool
) -> None:
    engine = Mock()
    executor = object.__new__(PyExecutor)
    executor._closed = False
    executor._resources_released = False
    executor.worker_started = True
    executor.kv_cache_transceiver = None
    executor.pending_encoder_steps = []
    executor.active_requests = []
    executor._response_channel = ResponseChannel()
    executor._pending_transfer_responses = []
    executor._pending_response_terminations = []
    executor.request_accumulated = []
    executor.control_requests = []
    executor.executor_request_queue = Mock()
    executor.enable_attention_dp = False
    executor._kv_connector_failed = False
    executor.shutdown_event = Mock()
    executor.hang_detector = Mock()
    executor.hang_detector.detected.return_value = False
    executor.worker_thread = Mock()
    executor.dist = types.SimpleNamespace(pp_size=1)
    executor._shutdown_sleep_wakeup_listeners = Mock()
    executor.encoder_launch_executor = None
    executor.kv_connector_manager = None
    executor.model_engine = engine
    executor.draft_model_engine = None
    from tensorrt_llm._torch.kv_cache_compression.runtime import bind_compression_manager
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager

    observer = (
        Mock()
        if legacy
        else KVCacheCompressionManager(types.SimpleNamespace(changes_physical_kv_length=False))
    )
    bind_compression_manager(
        observer, types.SimpleNamespace(world_size=1), Mock(spec=KVCacheManagerV2), None
    )
    if not legacy:
        observer.unbind_kv_cache_managers = Mock(wraps=observer.unbind_kv_cache_managers)
        observer.shutdown = Mock(wraps=observer.shutdown)
    key = ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER
    registered = {key: observer}
    executor.llm_args = types.SimpleNamespace(extra_resource_managers=registered)
    executor.resource_manager = types.SimpleNamespace(resource_managers=registered.copy())
    executor.virtual_memory_pools = None
    executor.sampler = object()
    executor.dwdp_manager = None
    executor.dense_dwdp_manager = None
    executor._profile_manager = Mock()

    with patch("torch.cuda.is_available", return_value=False):
        getattr(executor, shutdown_method)()

    if releases_model_owned_graphs:
        observer.shutdown.assert_called_once_with()
    else:
        from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator

        creator = object.__new__(KvCacheCreator)
        creator._llm_args = executor.llm_args
        resources = registered.copy()
        creator.teardown_managers(resources)
        assert key not in resources and registered[key] is observer
        if legacy:
            observer.shutdown.assert_called_once_with()
        else:
            observer.unbind_kv_cache_managers.assert_called_once_with()
            observer.shutdown.assert_not_called()
    executor.executor_request_queue.enqueue_shutdown_request.assert_called_once()
    executor._profile_manager.cleanup.assert_called_once()
    engine.release_executor_resources.assert_called_once_with(
        release_model_owned_graphs=releases_model_owned_graphs
    )
    if not releases_model_owned_graphs:
        # Failure between profiling and the next bind still ends the observer's lifetime.
        executor.shutdown()
        observer.shutdown.assert_called_once_with()
        if not legacy:
            observer.unbind_kv_cache_managers.assert_called_once_with()


@pytest.mark.parametrize(
    "request_flags, expected_gather",
    [
        ([False], False),
        ([True], True),
        ([False, False], False),
        ([False, True], True),
        ([True, False], True),
    ],
)
def test_forward_step_carries_context_logits_request_to_runner(request_flags, expected_gather):
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [
        types.SimpleNamespace(context_chunk_size=3, py_return_context_logits=flag)
        for flag in request_flags
    ]
    logits = torch.arange(len(request_flags) * 12).reshape(-1, 4)
    runner = Mock(spec=ScheduledModelRunner)
    runner.forward.side_effect = lambda inputs, **kwargs: {
        "logits": logits if inputs.gather_context_logits else logits[2::3]
    }
    with (
        patch("tensorrt_llm._torch.pyexecutor.model_engine.init_process_setup"),
        patch("tensorrt_llm._torch.pyexecutor.model_engine.configure_autotuner_nvmmh"),
        patch(
            "tensorrt_llm._torch.pyexecutor.model_engine.create_input_processor", return_value=None
        ),
        mock_target("tensorrt_llm._torch.pyexecutor.model_engine:ModelEngine._initialize_runner")(
            patch.object(ModelEngine, "_initialize_runner", autospec=True, return_value=runner)
        ),
    ):
        engine = ModelEngine(
            model_path="dummy",
            llm_args=TorchLlmArgs(model="dummy", cuda_graph_config=None),
            mapping=Mapping(),
            model=DummyModel(torch.float32),
        )
    new_tensors = object()
    executor = _forward_step_executor(engine)

    outputs = _run_forward_step(executor, batch, new_tensors)

    executor._handle_errors.assert_not_called()
    runner.forward.assert_called_once()
    inputs = runner.forward.call_args.args[0]
    assert inputs.batch is batch
    assert inputs.gather_context_logits is expected_gather
    assert inputs.new_tensors_device is new_tensors
    assert inputs.cache_indirection_buffer is executor.sampler.get_cache_indirection()
    assert runner.forward.call_args.kwargs["resource_manager"] is executor.resource_manager
    torch.testing.assert_close(outputs["logits"], logits if expected_gather else logits[2::3])


@pytest.mark.parametrize(
    "outputs, expected_draft_len",
    [
        ({"logits": None}, 2),
        ({"logits": None, "runtime_draft_len": 0}, 0),
        (torch.tensor([1.0]), 2),
    ],
    ids=["no-update", "update", "raw-output"],
)
def test_forward_step_passes_spec_state_and_takes_length_update(outputs, expected_draft_len):
    engine = Mock(route_capture=None)
    engine.forward.return_value = outputs
    executor = _forward_step_executor(engine, enable_spec_decode=True, runtime_draft_len=2)

    assert _run_forward_step(executor, ScheduledRequests()) is outputs

    assert engine.forward.call_args.kwargs["enable_spec_decode"] is True
    assert engine.forward.call_args.kwargs["runtime_draft_len"] == 2
    assert executor.runtime_draft_len == expected_draft_len
    if isinstance(outputs, dict):
        assert "runtime_draft_len" not in outputs


def test_speculation_gate_scores_only_completed_proposals(monkeypatch: pytest.MonkeyPatch) -> None:
    """A short handoff must not disable speculation when its only draft matches."""
    from tensorrt_llm._torch.speculative.interface import (
        FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR,
        SpeculativeDecodingMode,
    )
    from tensorrt_llm._torch.speculative.speculation_gate import SpeculationGate

    monkeypatch.setenv(FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR, "3")
    engine = Mock(route_capture=None)
    engine.spec_config.spec_dec_mode = SpeculativeDecodingMode.MTP
    engine.forward.return_value = {"logits": None}
    executor = _forward_step_executor(engine, enable_spec_decode=True, runtime_draft_len=3)
    executor.dist = types.SimpleNamespace(has_pp=False)
    executor.max_draft_len = 3
    executor.speculation_gate = SpeculationGate(1, 0.75)
    executor.speculation_permanently_disabled = False
    request = types.SimpleNamespace(
        py_request_id=7,
        is_dummy=False,
        py_received_draft_len=1,
        py_real_draft_len=0,
        num_draft_tokens=3,
        py_num_draft_tokens_verified=0,
        py_num_accepted_draft_tokens=1,
    )
    state = types.SimpleNamespace(
        requests=[request], runtime_draft_len=3, host=types.SimpleNamespace(new_tokens_lens=[2])
    )

    def forward() -> ScheduledRequests:
        batch = ScheduledRequests()
        batch.generation_requests = [request]
        _run_forward_step(executor, batch)
        return batch

    received = forward()
    request.py_received_draft_len = None
    empty = forward()
    request.py_real_draft_len = 1
    widened = forward()
    request.py_real_draft_len = 3
    # The next forward has already replaced the request's draft width.
    update = PyExecutor._update_batch_acceptance_rate
    assert update(executor, received, state) == (False, 1.0)
    assert update(executor, empty, state) == (False, None)
    # DSpark verifies one draft but produces three proposals for the next step.
    engine.spec_config.spec_dec_mode = SpeculativeDecodingMode.DSPARK
    engine.forward.return_value = {"logits": None, "runtime_draft_len": 1}
    narrow = forward()
    engine.forward.return_value = {"logits": None, "runtime_draft_len": 3}
    full = forward()
    assert update(executor, narrow, state) == (False, 1.0)
    # A matching padding token cannot raise the rate above one.
    request.py_num_accepted_draft_tokens = 2
    state.host.new_tokens_lens = [3]
    assert update(executor, widened, state) == (False, 1.0)
    # A shorter executed window also limits a full proposal.
    state.host.verify_lens = torch.tensor([3])
    assert update(executor, full, state) == (False, 1.0)
    assert not executor.speculation_permanently_disabled


def test_forward_step_finishes_inforward_snapshots_before_the_stream_handoff():
    """The snapshot copies run on the execution stream ahead of the batch's sampler event."""
    engine = Mock(route_capture=None)
    engine.forward.return_value = {"logits": None}
    executor = _forward_step_executor(engine)
    executor._finish_inforward_snapshots = True
    calls = []
    executor.kv_cache_manager.finish_inforward_snapshots.side_effect = lambda batch: calls.append(
        ("finish", batch)
    )
    executor._stream_ordering_events[1].record.side_effect = lambda stream: calls.append("handoff")
    batch = ScheduledRequests()

    _run_forward_step(executor, batch)

    assert calls == [("finish", batch), "handoff"]


@pytest.mark.parametrize(
    "case", ["first", "last", "intermediate_pp", "last_pp", "dummy", "warmup", "failed"]
)
def test_context_chunk_end(case):
    engine = Mock(route_capture=None)
    pp = case.endswith("_pp")
    engine.forward.return_value = None if pp else {}
    if case == "failed":
        engine.forward.side_effect = ValueError("model")
    executor = _forward_step_executor(engine)
    executor.dist = types.SimpleNamespace(is_last_pp_rank=case == "last_pp")
    executor.is_warmup = case == "warmup"
    observer = executor._on_context_chunk_end = Mock()
    batch = ScheduledRequests()
    req = types.SimpleNamespace(is_dummy=case == "dummy", context_chunk_size=2)
    if case == "first":
        batch.context_requests_chunking = [req]
    else:
        batch.context_requests_last_chunk = [req]
    _run_forward_step(executor, batch, microbatch_id=0 if pp else None)
    engine.forward.assert_called_once()
    if case == "failed":
        executor._handle_errors.assert_called_once_with("model")
    else:
        executor._handle_errors.assert_not_called()
    if case in ("first", "last", "intermediate_pp"):
        observer.assert_called_once_with([req])
    else:
        observer.assert_not_called()


def test_chunk_observer_runs_after_forward_handoff_and_before_position_changes():
    ex = _forward_step_executor(Mock(route_capture=None))
    batch = ScheduledRequests()
    req = types.SimpleNamespace(is_dummy=False, context_current_position=0, context_chunk_size=4)
    batch.context_requests_chunking = [req]
    observed = []

    def observe(requests):
        ex._kv_connector_wait_for_save.assert_called_once()
        ex._stream_ordering_events[1].record.assert_called_once_with(ex.execution_stream)
        observed.append(requests[0].context_current_position)
        raise ValueError("observer")

    ex._on_context_chunk_end = observe
    with pytest.raises(ValueError, match="observer"):
        _run_forward_step(ex, batch)
    assert observed == [0]
    ex._handle_errors.assert_not_called()


def test_forward_step_keeps_draft_len_when_forward_fails():
    engine = Mock(route_capture=None)
    engine.forward.side_effect = RuntimeError("decoder failure")
    executor = _forward_step_executor(engine, enable_spec_decode=True, runtime_draft_len=2)

    assert _run_forward_step(executor, ScheduledRequests()) is None

    executor._handle_errors.assert_called_once()
    assert executor.runtime_draft_len == 2


@pytest.mark.parametrize("case", ["real", "dummy", "empty", "failure", "no_outputs", "warmup"])
def test_scheduler_progress_requires_a_successful_real_forward(case):
    engine = Mock(route_capture=None)
    engine.forward.return_value = None if case == "no_outputs" else {}
    if case == "failure":
        engine.forward.side_effect = RuntimeError("decoder failure")
    executor = _forward_step_executor(engine)
    executor._is_kv_manager_v2 = True
    executor.is_warmup = case == "warmup"
    executor._scheduler_progress_since_vote = False
    executor._scheduler_stall_rounds = 2
    executor._wait_for_model_engine_input_copy = Mock()
    executor.dist = types.SimpleNamespace(tp_size=1, cp_size=1, pp_size=1)
    batch = ScheduledRequests()
    if case != "empty":
        batch.generation_requests = [types.SimpleNamespace(is_dummy=case == "dummy")]
    _run_forward_step(executor, batch)
    assert executor._scheduler_progress_since_vote is (case == "real")
    if case == "failure":
        executor._handle_errors.assert_called_once()
    else:
        executor._handle_errors.assert_not_called()
    # A completed forward clears the next stall vote even if its request has
    # already left the scheduler's current batch.
    PyExecutor._fail_scheduler_requests(executor, ScheduledRequests())
    assert executor._scheduler_stall_rounds == (0 if case == "real" else 2)


def _request_with_end_id(end_id: int | None) -> LlmRequest:
    return LlmRequest(
        request_id=1,
        max_new_tokens=1,
        input_tokens=[1],
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        end_id=end_id,
    )


@pytest.mark.parametrize("end_id", [None, -1, 0, 127])
def test_validate_token_id_range_accepts_end_id(end_id) -> None:
    model = Mock(spec=DecoderModelForCausalLM)
    object.__setattr__(model, "lm_head", types.SimpleNamespace(num_embeddings=128))
    executor = object.__new__(PyExecutor)
    executor.model_engine = types.SimpleNamespace(model=model)
    executor._num_embeddings = model.lm_head.num_embeddings
    request = _request_with_end_id(end_id)

    PyExecutor._validate_token_id_range(
        executor,
        request,
    )


@pytest.mark.parametrize("end_id", [-2, 128])
def test_validate_token_id_range_rejects_end_id(end_id) -> None:
    model = Mock(spec=DecoderModelForCausalLM)
    object.__setattr__(model, "lm_head", types.SimpleNamespace(num_embeddings=128))
    executor = object.__new__(PyExecutor)
    executor.model_engine = types.SimpleNamespace(model=model)
    executor._num_embeddings = model.lm_head.num_embeddings
    request = _request_with_end_id(end_id)

    with pytest.raises(ValueError, match=rf"EndId \({end_id}\) is not within acceptable range"):
        PyExecutor._validate_token_id_range(
            executor,
            request,
        )


@pytest.mark.parametrize(
    "model_class_name",
    [
        "BartForConditionalGeneration",
        "T5ForConditionalGeneration",
        "WhisperForConditionalGeneration",
    ],
)
@pytest.mark.parametrize("end_id", [-1, 127])
def test_validate_token_id_range_accepts_encoder_decoder_end_id(model_class_name, end_id) -> None:
    model = Mock(spec=getattr(torch_models, model_class_name))
    object.__setattr__(model, "lm_head", types.SimpleNamespace(num_embeddings=128))
    executor = make_partial_executor(
        is_encoder_decoder=True,
        model_engine=types.SimpleNamespace(model=model),
        _num_embeddings=model.lm_head.num_embeddings,
    )
    request = _request_with_end_id(end_id)

    executor._validate_token_id_range(request)


@pytest.mark.parametrize(
    "model_class_name",
    [
        "BartForConditionalGeneration",
        "T5ForConditionalGeneration",
        "WhisperForConditionalGeneration",
    ],
)
@pytest.mark.parametrize("end_id", [-2, 128])
def test_validate_token_id_range_rejects_encoder_decoder_end_id(model_class_name, end_id) -> None:
    model = Mock(spec=getattr(torch_models, model_class_name))
    object.__setattr__(model, "lm_head", types.SimpleNamespace(num_embeddings=128))
    executor = make_partial_executor(
        is_encoder_decoder=True,
        model_engine=types.SimpleNamespace(model=model),
        _num_embeddings=model.lm_head.num_embeddings,
    )
    request = _request_with_end_id(end_id)

    with pytest.raises(ValueError, match=rf"EndId \({end_id}\) is not within acceptable range"):
        executor._validate_token_id_range(request)


def _make_remote_tail_executor_and_request(
    prompt_len: int = 256, context_only: bool = True
) -> tuple[types.SimpleNamespace, types.SimpleNamespace]:
    model = types.SimpleNamespace(
        disagg_context_only=context_only,
        disagg_remote_tail_replay=True,
        decoder_replay_split=20,
        decoder_replay_window=128,
    )
    executor = types.SimpleNamespace(
        model_engine=types.SimpleNamespace(model=types.SimpleNamespace(model=model)),
        kv_cache_transceiver=types.SimpleNamespace(pipeline_transfer_enabled=False),
        scheduler=types.SimpleNamespace(max_context_length=8192),
        max_num_tokens=8192,
        resource_manager=types.SimpleNamespace(
            resource_managers={
                ResourceManagerType.KV_CACHE_MANAGER: types.SimpleNamespace(
                    enable_block_reuse=False
                )
            }
        ),
    )
    request = types.SimpleNamespace(
        prompt_len=prompt_len,
        py_disaggregated_params=types.SimpleNamespace(remote_tail_start=None, schedule_style=None),
        py_llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
        py_beam_width=1,
        py_return_context_logits=False,
        py_multimodal_data=None,
        py_csa2_remote_tail_mode=None,
        py_csa2_remote_tail_start=None,
        py_csa2_remote_tail_split=None,
    )
    return executor, request


@pytest.mark.parametrize("context_only", [False, True])
@pytest.mark.parametrize("prompt_len, expected_start", [(1, 0), (64, 0), (128, 0), (256, 128)])
def test_remote_tail_context_contract_covers_short_prompts(
    context_only: bool, prompt_len: int, expected_start: int
) -> None:
    executor, request = _make_remote_tail_executor_and_request(prompt_len, context_only)

    PyExecutor._configure_csa2_remote_tail(executor, request)

    assert request.py_csa2_remote_tail_mode == "source"
    assert request.py_csa2_remote_tail_start == expected_start
    assert request.py_csa2_remote_tail_split == 20


@pytest.mark.parametrize("prompt_len, expected_start", [(64, 0), (128, 0), (256, 128)])
def test_remote_tail_destination_accepts_matching_boundary(
    prompt_len: int, expected_start: int
) -> None:
    executor, request = _make_remote_tail_executor_and_request(prompt_len, context_only=False)
    request.py_llm_request_type = LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
    request.py_disaggregated_params.remote_tail_start = expected_start

    PyExecutor._configure_csa2_remote_tail(executor, request)

    assert request.py_csa2_remote_tail_mode == "destination"
    assert request.py_csa2_remote_tail_start == expected_start


@pytest.mark.parametrize("prompt_len, expected_start", [(64, 0), (128, 0), (256, 128)])
def test_remote_tail_generation_first_derives_destination_boundary(
    prompt_len: int, expected_start: int
) -> None:
    executor, request = _make_remote_tail_executor_and_request(prompt_len, context_only=False)
    request.py_llm_request_type = LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
    request.py_disaggregated_params.schedule_style = DisaggScheduleStyle.GENERATION_FIRST

    PyExecutor._configure_csa2_remote_tail(executor, request)

    assert request.py_disaggregated_params.remote_tail_start == expected_start
    assert request.py_csa2_remote_tail_mode == "destination"
    assert request.py_csa2_remote_tail_start == expected_start


@pytest.mark.parametrize("tail_start", [0, 128])
def test_completed_remote_tail_receive_restarts_local_context(tail_start: int) -> None:
    class TailRequest(types.SimpleNamespace):
        @property
        def is_disagg_generation_transmission_complete(self) -> bool:
            return self.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE

    destination = TailRequest(
        state=LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE,
        py_csa2_remote_tail_mode="destination",
        py_csa2_remote_tail_start=tail_start,
        context_current_position=256,
        context_chunk_size=128,
        decoding_iter=1,
        py_decoding_iter=1,
        py_draft_tokens=[1],
        py_kv_transfer_start_time=1.0,
        py_kv_transfer_timed_out=True,
    )
    pending = TailRequest(
        state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
        py_csa2_remote_tail_mode="destination",
    )
    source = TailRequest(
        state=LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE,
        py_csa2_remote_tail_mode="source",
    )
    executor = object.__new__(PyExecutor)
    executor.active_requests = [destination, pending, source]

    PyExecutor._activate_completed_remote_tails(executor)

    assert destination.state == LlmRequestState.CONTEXT_INIT
    assert destination.context_current_position == tail_start
    assert destination.context_chunk_size == 0
    assert destination.decoding_iter == destination.py_decoding_iter == 0
    assert destination.py_draft_tokens == []
    assert destination.py_kv_transfer_start_time is None
    assert destination.py_kv_transfer_timed_out is False
    assert pending.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    assert source.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE

    PyExecutor._activate_completed_remote_tails(executor)
    assert destination.context_current_position == tail_start


@pytest.mark.parametrize("prompt_len, received_start", [(64, -64), (128, 1), (256, 0)])
def test_remote_tail_destination_rejects_mismatched_boundary(
    prompt_len: int, received_start: int
) -> None:
    executor, request = _make_remote_tail_executor_and_request(prompt_len, context_only=False)
    request.py_llm_request_type = LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
    request.py_disaggregated_params.remote_tail_start = received_start

    with pytest.raises(ValueError, match="boundary differs"):
        PyExecutor._configure_csa2_remote_tail(executor, request)


@pytest.mark.parametrize(
    "request_type",
    [
        LlmRequestType.LLMREQUEST_TYPE_CONTEXT_AND_GENERATION,
        LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
    ],
)
def test_context_model_without_decoder_rejects_non_context_requests(
    request_type: LlmRequestType,
) -> None:
    executor, request = _make_remote_tail_executor_and_request()
    request.py_llm_request_type = request_type

    with pytest.raises(ValueError, match="requires a context-only request"):
        PyExecutor._configure_csa2_remote_tail(executor, request)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("request_type", "max_new_tokens", "overlap", "rejected"),
    [
        (LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY, 1, False, True),
        (LlmRequestType.LLMREQUEST_TYPE_CONTEXT_AND_GENERATION, 2, False, True),
        (LlmRequestType.LLMREQUEST_TYPE_CONTEXT_AND_GENERATION, 1, True, False),
        (LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY, 2, True, True),
        (LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY, 2, False, False),
        (LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY, 1, True, False),
    ],
)
def test_dspark_context_worker_rejects_requests_that_would_decode(
    request_type: LlmRequestType, max_new_tokens: int, overlap: bool, rejected: bool
) -> None:
    executor = types.SimpleNamespace(
        model_engine=types.SimpleNamespace(_dspark_context_worker=True),
        disable_overlap_scheduler=not overlap,
        _configure_csa2_remote_tail=Mock(),
        _is_kv_manager_v2=True,
        kv_cache_manager=types.SimpleNamespace(validate_completion_capacity=Mock()),
        kv_cache_transceiver=None,
        max_beam_width=1,
        _validate_token_id_range=Mock(),
        _validate_embedding_bias=Mock(),
        _validate_request_budget=Mock(),
        sampler=Mock(),
    )
    request = LlmRequest(
        request_id=41,
        max_new_tokens=max_new_tokens,
        input_tokens=[1, 2, 3],
        sampling_config=SamplingConfig(),
        is_streaming=False,
        llm_request_type=request_type,
    )
    if rejected:
        with pytest.raises(ValueError, match="DSpark context worker cannot run decode"):
            PyExecutor._validate_request(executor, request)
        executor.kv_cache_manager.validate_completion_capacity.assert_not_called()
        executor.sampler.validate_request.assert_not_called()
    else:
        PyExecutor._validate_request(executor, request)
        executor.kv_cache_manager.validate_completion_capacity.assert_called_once_with(request)
        executor.sampler.validate_request.assert_called_once_with(request)


@pytest.mark.parametrize("reserves_completion", [False, True])
def test_arrival_leaves_guaranteed_no_evict_to_the_budget_check(reserves_completion: bool) -> None:
    """Under GUARANTEED_NO_EVICT the budget check rejects an impossible request on arrival."""
    executor = types.SimpleNamespace(
        model_engine=types.SimpleNamespace(),
        _configure_csa2_remote_tail=Mock(),
        _is_kv_manager_v2=True,
        kv_cache_manager=types.SimpleNamespace(
            reserves_completion=reserves_completion, validate_completion_capacity=Mock()
        ),
        kv_cache_transceiver=None,
        max_beam_width=1,
        _validate_token_id_range=Mock(),
        _validate_embedding_bias=Mock(),
        _validate_request_budget=Mock(),
        sampler=Mock(),
    )
    request = LlmRequest(
        request_id=42,
        max_new_tokens=2,
        input_tokens=[1, 2, 3],
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    PyExecutor._validate_request(executor, request)
    executor._validate_request_budget.assert_called_once_with(request)
    if reserves_completion:
        executor.kv_cache_manager.validate_completion_capacity.assert_not_called()
    else:
        executor.kv_cache_manager.validate_completion_capacity.assert_called_once_with(request)


@pytest.mark.parametrize("is_warmup", [False, True])
@pytest.mark.parametrize("has_transceiver", [False, True])
def test_context_model_capacity_profile_uses_real_dummy_requests(
    is_warmup: bool, has_transceiver: bool
) -> None:
    from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.llm_request import executor_request_to_llm_request

    model_engine = types.SimpleNamespace(
        model=types.SimpleNamespace(
            model_config=types.SimpleNamespace(
                pretrained_config=types.SimpleNamespace(vocab_size=512)
            )
        ),
        use_mrope=False,
    )
    with patch.object(
        KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManager
    ):
        creator = KvCacheCreator(
            model_engine=model_engine,
            mapping=Mapping(),
            net_max_seq_len=256,
            kv_connector_manager=None,
            max_num_tokens=256,
            max_beam_width=1,
            tokens_per_block=32,
            max_seq_len=256,
            max_batch_size=1,
            kv_cache_config=KvCacheConfig(),
            llm_args=types.SimpleNamespace(
                cache_transceiver_config=None, disable_overlap_scheduler=False
            ),
            speculative_config=None,
            sparse_attention_config=None,
            profiling_stage_data=None,
            is_disagg=False,
        )
    (dummy,) = creator._create_dummy_context_requests(256)
    request = executor_request_to_llm_request(
        41, dummy, child_req_ids=[], exclude_last_generation_logits=False
    )
    executor, _ = _make_remote_tail_executor_and_request()
    executor.is_warmup = is_warmup
    executor._is_kv_manager_v2 = True
    if not has_transceiver:
        executor.kv_cache_transceiver = None
    executor.max_beam_width = 1
    executor.kv_cache_manager = Mock(spec=KVCacheManagerV2)
    executor.sampler = Mock()
    executor._configure_csa2_remote_tail = types.MethodType(
        PyExecutor._configure_csa2_remote_tail, executor
    )
    executor._validate_token_id_range = Mock()
    executor._validate_request_budget = Mock()
    executor._validate_embedding_bias = Mock()

    if is_warmup:
        PyExecutor._validate_request(executor, request)
        executor.sampler.validate_request.assert_called_once_with(request)
        executor._validate_request_budget.assert_called_once_with(request)
    else:
        with pytest.raises(ValueError, match="requires a context-only request") as error:
            PyExecutor._validate_request(executor, request)
        assert "is_warmup=False" in str(error.value)
        assert f"has_kv_transceiver={has_transceiver}" in str(error.value)
        assert "max_new_tokens=1" in str(error.value)
        executor.sampler.validate_request.assert_not_called()

    # Profiling must execute all context rows and finish locally. Attaching a
    # remote-tail contract here would truncate the peak-memory measurement.
    assert request.context_remaining_length == 256
    assert request.py_csa2_remote_tail_mode is None
    assert request.py_csa2_remote_tail_start is None


def _retention(
    decode_duration_ms: int | None = None, range_duration_ms: int | None = None
) -> KvCacheRetentionConfig:
    token_range = KvCacheRetentionConfig.TokenRangeRetentionConfig(
        0,
        None,
        80,
        None if range_duration_ms is None else timedelta(milliseconds=range_duration_ms),
    )
    return KvCacheRetentionConfig(
        [token_range],
        decode_retention_priority=50,
        decode_duration_ms=(
            None if decode_duration_ms is None else timedelta(milliseconds=decode_duration_ms)
        ),
    )


@pytest.mark.parametrize(
    "retention, enable_block_reuse, has_cp_helix, has_transceiver, rejected",
    [
        (_retention(decode_duration_ms=100), True, True, False, True),
        (_retention(range_duration_ms=100), True, True, False, True),
        (_retention(), True, True, False, False),
        (_retention(decode_duration_ms=100), False, True, False, False),
        (_retention(decode_duration_ms=100), True, False, False, False),
        (_retention(decode_duration_ms=100), True, True, True, False),
    ],
    ids=["decode_duration", "range_duration", "priority_only", "no_reuse", "no_helix", "disagg"],
)
def test_retention_duration_rejected_with_reuse_under_agg_helix(
    retention: KvCacheRetentionConfig,
    enable_block_reuse: bool,
    has_cp_helix: bool,
    has_transceiver: bool,
    rejected: bool,
) -> None:
    """Each aggregated helix CP rank would expire a retention duration on its
    own clock and evict different blocks; priorities alone stay rank-invariant."""
    executor = types.SimpleNamespace(
        _configure_csa2_remote_tail=Mock(),
        _is_kv_manager_v2=True,
        _kv_connector_moves_kv=False,
        kv_cache_manager=types.SimpleNamespace(
            enable_block_reuse=enable_block_reuse, validate_completion_capacity=Mock()
        ),
        dist=types.SimpleNamespace(
            mapping=types.SimpleNamespace(has_cp_helix=lambda: has_cp_helix), pp_size=1
        ),
        kv_cache_transceiver=(
            types.SimpleNamespace(pipeline_transfer_enabled=False) if has_transceiver else None
        ),
        _validate_token_id_range=Mock(),
        _validate_embedding_bias=Mock(),
        sampler=Mock(),
        model_engine=None,
        _validate_request_budget=Mock(),
    )
    request = types.SimpleNamespace(
        raise_if_validation_failed=Mock(),
        kv_cache_retention_config=retention,
        py_disaggregated_params=None,
        sampling_config=None,
        py_multimodal_data=None,
    )
    if rejected:
        with pytest.raises(ValueError, match="retention duration_ms is not supported"):
            PyExecutor._validate_request(executor, request)
    else:
        PyExecutor._validate_request(executor, request)


@pytest.mark.parametrize(
    "unsupported",
    [
        "serving",
        "parameters",
        "generation",
        "tokens",
        "beam",
        "logits",
        "multimodal",
    ],
)
def test_context_model_capacity_profile_exception_is_narrow(unsupported: str) -> None:
    executor, request = _make_remote_tail_executor_and_request()
    executor.is_warmup = True
    executor.kv_cache_transceiver = None
    request.py_disaggregated_params = None
    request.py_llm_request_type = LlmRequestType.LLMREQUEST_TYPE_CONTEXT_AND_GENERATION
    request.max_new_tokens = 1
    if unsupported == "serving":
        executor.is_warmup = False
    elif unsupported == "parameters":
        request.py_disaggregated_params = types.SimpleNamespace(remote_tail_start=None)
    elif unsupported == "generation":
        request.py_llm_request_type = LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
    elif unsupported == "tokens":
        request.max_new_tokens = 2
    elif unsupported == "beam":
        request.py_beam_width = 2
    elif unsupported == "logits":
        request.py_return_context_logits = True
    else:
        request.py_multimodal_data = {"image": object()}

    with pytest.raises(ValueError, match="requires a context-only request"):
        PyExecutor._configure_csa2_remote_tail(executor, request)


@pytest.mark.parametrize("missing", ["parameters", "transceiver"])
def test_context_model_without_decoder_requires_disaggregation(missing: str) -> None:
    executor, request = _make_remote_tail_executor_and_request()
    if missing == "parameters":
        request.py_disaggregated_params = None
    else:
        executor.kv_cache_transceiver = None

    with pytest.raises(ValueError, match="disaggregated parameters and a KV transceiver"):
        PyExecutor._configure_csa2_remote_tail(executor, request)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("disagg_remote_tail_replay", False, "requires remote-tail replay"),
        ("decoder_replay_split", None, "requires a valid remote-tail split"),
        ("decoder_replay_split", 0, "requires a valid remote-tail split"),
        ("decoder_replay_window", 0, "requires a valid remote-tail split"),
    ],
)
def test_context_model_without_decoder_requires_replay_configuration(
    field: str, value: object, message: str
) -> None:
    executor, request = _make_remote_tail_executor_and_request()
    setattr(executor.model_engine.model.model, field, value)

    with pytest.raises(ValueError, match=message):
        PyExecutor._configure_csa2_remote_tail(executor, request)


@pytest.mark.parametrize("context_only", [False, True])
@pytest.mark.parametrize(
    "field, value, message",
    [
        ("py_beam_width", 2, "requires beam_width == 1"),
        ("py_return_context_logits", True, "does not support context logits"),
        ("py_multimodal_data", {"image": object()}, "supports text prompts only"),
        ("py_prompt_embeds", object(), "does not support prompt_embeds"),
    ],
)
def test_remote_tail_short_prompt_rejects_unsupported_requests(
    context_only: bool, field: str, value: object, message: str
) -> None:
    executor, request = _make_remote_tail_executor_and_request(64, context_only)
    setattr(request, field, value)

    with pytest.raises(ValueError, match=message):
        PyExecutor._configure_csa2_remote_tail(executor, request)


def test_remote_tail_destination_rejects_prompt_embeds_identity() -> None:
    # A generation-only request carries the rows' identity but no rows to replay.
    from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds

    executor, request = _make_remote_tail_executor_and_request(64, context_only=False)
    request.py_llm_request_type = LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
    request.py_disaggregated_params.remote_tail_start = 0
    request.py_prompt_embeds = build_prompt_embeds([0] * 64, torch.ones(64, 4))[1].identity_only()

    with pytest.raises(ValueError, match="does not support prompt_embeds"):
        PyExecutor._configure_csa2_remote_tail(executor, request)


@pytest.mark.parametrize("context_only", [False, True])
def test_remote_tail_rejects_pipelined_transfer(context_only: bool) -> None:
    executor, request = _make_remote_tail_executor_and_request(64, context_only)
    executor.kv_cache_transceiver.pipeline_transfer_enabled = True

    with pytest.raises(ValueError, match="does not support pipelined transfer"):
        PyExecutor._configure_csa2_remote_tail(executor, request)


@pytest.mark.parametrize("limited_by", ["max_num_tokens", "max_context_length"])
def test_remote_tail_rejects_replay_window_larger_than_batch(limited_by: str) -> None:
    executor, request = _make_remote_tail_executor_and_request()
    if limited_by == "max_num_tokens":
        executor.max_num_tokens = 64
    else:
        executor.scheduler.max_context_length = 64

    with pytest.raises(ValueError, match=f"replay window exceeds {limited_by}"):
        PyExecutor._configure_csa2_remote_tail(executor, request)


def test_model_without_remote_tail_does_not_inspect_request() -> None:
    executor = object.__new__(PyExecutor)
    executor.model_engine = types.SimpleNamespace(model=None)
    request = _request_with_end_id(None)

    with patch.object(
        LlmRequest, "__getattribute__", side_effect=AssertionError("Request must not be read")
    ):
        executor._configure_csa2_remote_tail(request)


def _make_admission_executor(model, requests):
    """An executor whose `_fetch_and_activate_new_requests` and `_validate_request` are the
    real ones, over a model engine holding `model`; everything else they touch is a stub."""
    executor = types.SimpleNamespace(
        model_engine=types.SimpleNamespace(model=model),
        _is_kv_manager_v2=False,
        kv_cache_manager=None,
        kv_cache_transceiver=None,
        max_beam_width=1,
        sampler=Mock(),
        waiting_queue=object(),
        active_requests=[],
        _mm_encoder_item_scheduling_enabled=False,
        _fetch_new_requests=Mock(return_value=requests),
        _configure_csa2_remote_tail=Mock(),
        _validate_token_id_range=Mock(),
        _validate_request_budget=Mock(),
        _validate_embedding_bias=Mock(),
        _handle_errors=Mock(),
        _postlaunch_items=[],
        is_shutdown=False,
        control_requests=[],
        _num_embeddings=1234,
    )
    executor._validate_request = types.MethodType(PyExecutor._validate_request, executor)
    executor._respond_if_invalid = types.MethodType(PyExecutor._respond_if_invalid, executor)
    return executor


def _make_admission_request(request_id: int) -> types.SimpleNamespace:
    return make_llm_request_stub(
        request_id=request_id,
        child_requests=[],
        py_embedding_bias=None,
        is_generation_only_request=False,
        py_disaggregated_params=None,
        sampling_config=None,
        raise_if_validation_failed=Mock(),
    )


@pytest.mark.parametrize("offload", [False, True], ids=["resident", "offload"])
@pytest.mark.parametrize(
    "request_type",
    [
        LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
        LlmRequestType.LLMREQUEST_TYPE_CONTEXT_AND_GENERATION,
    ],
    ids=["context_only", "context_and_generation"],
)
def test_sparse_offload_admission_fails_only_prefill_request(
    offload: bool, request_type: LlmRequestType
) -> None:
    def make_request(request_id: int, kind: LlmRequestType) -> LlmRequest:
        return LlmRequest(
            request_id=request_id,
            max_new_tokens=16,
            input_tokens=[1, 2, 3],
            sampling_config=SamplingConfig(1),
            is_streaming=False,
            draft_tokens=None,
            llm_request_type=kind,
        )

    generation_only = LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
    requests = [
        make_request(1, generation_only),
        make_request(2, request_type),
        make_request(3, generation_only),
    ]
    assert requests[0].is_disagg_generation_init_state
    assert requests[2].is_disagg_generation_init_state
    existing = make_request(0, generation_only)
    existing.state = LlmRequestState.GENERATION_IN_PROGRESS
    executor = _make_admission_executor(None, requests)
    executor._decode_only = offload
    executor.active_requests.append(existing)

    admitted = PyExecutor._fetch_and_activate_new_requests(executor)

    expected = [requests[0], requests[2]] if offload else requests
    assert admitted == expected
    assert executor.active_requests == [existing, *expected]
    assert [call.args[0] for call in executor.sampler.validate_request.call_args_list] == expected
    if offload:
        executor._handle_errors.assert_called_once_with(
            "Sparse KV offload supports generation-only requests; route prefill to a context worker.",
            requests=[requests[1]],
            charge_budget=False,
        )
    else:
        executor._handle_errors.assert_not_called()

    followup = make_request(4, generation_only)
    executor._fetch_new_requests.return_value = [followup]
    assert PyExecutor._fetch_and_activate_new_requests(executor) == [followup]
    assert executor.active_requests == [existing, *expected, followup]
    assert executor._handle_errors.call_count == int(offload)


# Every submission route narrows a bias to float32: from this magnitude it rounds to inf, and
# just below it to float32 max.
_FLOAT32_OVERFLOW = 2.0**128 - 2.0**103
_LARGEST_FINITE_BIAS = math.nextafter(_FLOAT32_OVERFLOW, 0.0)


@pytest.mark.parametrize(
    "bad_entry, message",
    [
        ((-1, 1.0), "Embedding bias index must be in [0, 9]"),
        ((10, 1.0), "Embedding bias index must be in [0, 9]"),
        ((5, float("inf")), "Embedding bias values must be finite in float32"),
        ((5, -1e39), "Embedding bias values must be finite in float32"),
        ((5, _FLOAT32_OVERFLOW), "Embedding bias values must be finite in float32"),
        ((5, -_FLOAT32_OVERFLOW), "Embedding bias values must be finite in float32"),
        ((5, 1e39), "Embedding bias values must be finite in float32"),
        ((5, float("nan")), "Embedding bias values must be finite in float32"),
    ],
)
def test_embedding_bias_rejection_is_per_request(
    bad_entry: tuple[int, float], message: str
) -> None:
    model = types.SimpleNamespace(embedding_bias_vocab_size=10)
    requests = [_make_admission_request(i) for i in range(3)]
    for request, entry in zip(
        requests, ((0, -_LARGEST_FINITE_BIAS), bad_entry, (9, _LARGEST_FINITE_BIAS))
    ):
        request.py_embedding_bias = (entry,)
    executor = _make_admission_executor(model, requests)
    executor._num_embeddings = None
    executor._validate_embedding_bias = types.MethodType(
        PyExecutor._validate_embedding_bias, executor
    )

    assert PyExecutor._fetch_and_activate_new_requests(executor) == [requests[0], requests[2]]
    assert executor.active_requests == [requests[0], requests[2]]
    executor._handle_errors.assert_called_once_with(
        message, requests=[requests[1]], charge_budget=False
    )


@pytest.mark.parametrize("bad_value", [float("nan"), 1e39, _FLOAT32_OVERFLOW, -_FLOAT32_OVERFLOW])
def test_embedding_bias_values_are_checked_without_a_vocabulary_size(bad_value: float) -> None:
    requests = [_make_admission_request(i) for i in range(2)]
    # Without a vocabulary size an index is not checked.
    requests[0].py_embedding_bias = ((10**6, _LARGEST_FINITE_BIAS), (7, -_LARGEST_FINITE_BIAS))
    requests[1].py_embedding_bias = ((5, bad_value),)
    executor = _make_admission_executor(types.SimpleNamespace(), requests)
    executor._num_embeddings = None
    executor._validate_embedding_bias = types.MethodType(
        PyExecutor._validate_embedding_bias, executor
    )

    assert PyExecutor._fetch_and_activate_new_requests(executor) == [requests[0]]
    executor._handle_errors.assert_called_once_with(
        "Embedding bias values must be finite in float32",
        requests=[requests[1]],
        charge_budget=False,
    )


def test_model_validation_fails_only_the_request_it_rejects() -> None:
    requests = [_make_admission_request(i) for i in range(3)]

    def validate_request(request: types.SimpleNamespace) -> None:
        if request.request_id == 1:
            raise ValueError("frame too large")

    model = types.SimpleNamespace(validate_request=Mock(side_effect=validate_request))
    executor = _make_admission_executor(model, requests)

    admitted = PyExecutor._fetch_and_activate_new_requests(executor)

    assert admitted == [requests[0], requests[2]]
    assert executor.active_requests == [requests[0], requests[2]]
    executor._handle_errors.assert_called_once_with(
        "frame too large", requests=[requests[1]], charge_budget=False
    )
    assert [call.args[0] for call in model.validate_request.call_args_list] == requests
    # The checks after the model's still run for the requests it admitted.
    assert executor._validate_request_budget.call_count == 2


def test_failed_parent_fails_its_child_sequences() -> None:
    parent, child, other = (_make_admission_request(i) for i in (1, 10, 2))
    parent.child_requests = [child]

    def validate_request(request: types.SimpleNamespace) -> None:
        if request.request_id == 1:
            raise ValueError("over budget")

    model = types.SimpleNamespace(validate_request=Mock(side_effect=validate_request))
    executor = _make_admission_executor(model, [parent, child, other])

    admitted = PyExecutor._fetch_and_activate_new_requests(executor)

    assert admitted == [other]
    executor._handle_errors.assert_called_once_with(
        "over budget", requests=[parent, child], charge_budget=False
    )
    assert [call.args[0] for call in model.validate_request.call_args_list] == [parent, other]


@pytest.mark.parametrize("child_first", [False, True])
@pytest.mark.parametrize("separate_calls", [False, True])
def test_failed_sequence_group_gets_one_error_response(
    child_first: bool, separate_calls: bool
) -> None:
    group = SequenceGroupState(size=2)

    def sequence(request_id: int, parent_id: int | None) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            py_request_id=request_id,
            is_child=parent_id is not None,
            parent_request_id=parent_id,
            py_client_id=7,
            context_remaining_length=0,
            py_sequence_group=group,
        )

    parent, child = sequence(1, None), sequence(10, 1)
    executor = MagicMock(
        enable_attention_dp=False,
        kv_connector_manager=None,
        _fatal_error=None,
        active_requests=[parent, child],
        _pending_transfer_responses=[],
        _pending_response_terminations=[],
    )
    executor._transfer_owns_request_blocks.return_value = False
    executor._held_transfer_failures.return_value = {}
    executor._publish_responses_and_terminate = types.MethodType(
        PyExecutor._publish_responses_and_terminate, executor
    )
    ended_groups: dict = {}
    executor._ended_sequence_groups.return_value = ended_groups

    failed = [child, parent] if child_first else [parent, child]
    for requests in [failed[:1], failed[1:]] if separate_calls else [failed]:
        PyExecutor._handle_errors(executor, "over budget", requests=requests, charge_budget=False)

    responses = [
        (req_id, response.request_id, response.has_error(), response.error_msg)
        for call in executor._enqueue_responses.call_args_list
        for req_id, response in call.args[0]
    ]
    assert responses == [(1, 1, True, "over budget")]
    assert ended_groups == {id(group): group}
    assert executor.active_requests == []
    assert [call.args[0] for call in executor._terminate_request.call_args_list] == failed


def test_child_waits_for_its_groups_buffered_error() -> None:
    executor = types.SimpleNamespace(_pending_transfer_responses=[(1, object())])
    child = types.SimpleNamespace(py_request_id=10, is_child=True, parent_request_id=1)
    other = types.SimpleNamespace(py_request_id=20, is_child=True, parent_request_id=2)

    assert PyExecutor._has_pending_response(executor, child)
    assert not PyExecutor._has_pending_response(executor, other)


@pytest.mark.parametrize("single", [False, True], ids=["await_any", "await_single"])
def test_sequence_group_drains_in_publication_order(single: bool) -> None:
    """A child's error drains after the group's tokens, and nothing drains after it."""
    group = SequenceGroupState(size=2)

    def sequence(request_id: int, parent_id: int | None) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            py_request_id=request_id,
            is_child=parent_id is not None,
            parent_request_id=parent_id,
            py_client_id=7,
            context_remaining_length=0,
            py_sequence_group=group,
            py_decoding_iter=1,
            py_batch_idx=None,
        )

    def token(request: types.SimpleNamespace, **_: object) -> LlmResponse:
        # As LlmRequest.create_response: a child answers under its parent's id.
        return LlmResponse(
            request_id=request.parent_request_id if request.is_child else request.py_request_id,
            result=types.SimpleNamespace(is_final=False, sequence=request.py_request_id),
            client_id=request.py_client_id,
        )

    parent, child = sequence(1, None), sequence(10, 1)
    channel = ResponseChannel()
    executor = MagicMock(
        enable_attention_dp=False,
        kv_connector_manager=None,
        _fatal_error=None,
        active_requests=[parent, child],
        _pending_transfer_responses=[],
        _pending_response_terminations=[],
    )
    executor._transfer_owns_request_blocks.return_value = False
    executor._held_transfer_failures.return_value = {}
    executor._publish_responses_and_terminate = types.MethodType(
        PyExecutor._publish_responses_and_terminate, executor
    )
    executor._enqueue_responses.side_effect = channel.publish

    with patch("tensorrt_llm._torch.pyexecutor.py_executor.prepare_response", side_effect=token):
        PyExecutor._handle_first_token_response(
            executor, types.SimpleNamespace(generation_requests=[parent, child])
        )
    PyExecutor._handle_errors(executor, "bad grammar", requests=[child], charge_budget=False)
    # The surviving parent's last token, published in the same pass.
    channel.publish([(1, token(parent))])
    drained = (
        channel.await_single(1, 0, **_NO_EXECUTOR_ERROR)
        if single
        else channel.await_any(0, **_NO_SHUTDOWN)
    )

    assert [(r.request_id, r.error_msg, getattr(r.result, "sequence", None)) for r in drained] == [
        (1, None, 1),
        (1, None, 10),
        (1, "bad grammar", None),
    ]

    # The single-process worker ends the shared result on the error; every
    # token before it still finds the result.
    delivered = []
    worker = types.SimpleNamespace(
        result_queue=None,
        _results={7: types.SimpleNamespace(queue=types.SimpleNamespace(put=delivered.append))},
        _refused_client_ids=set(),
    )
    worker.return_queue = types.MethodType(BaseWorker.return_queue, worker)
    worker._pop_result = worker._results.pop
    with patch("tensorrt_llm.executor.base_worker._maybe_wrap_response", lambda _, r: r):
        AwaitResponseHelper.handle_for_worker(types.SimpleNamespace(worker=worker), drained)
    assert delivered == drained
    assert worker._results == {}

    # After a reader took the error, a later token of the group stays dropped;
    # another group still delivers.
    other = sequence(2, None)
    other.py_sequence_group = SequenceGroupState()
    channel.publish([(1, token(parent)), (2, token(other))])
    assert channel.await_single(1, 0, **_NO_EXECUTOR_ERROR) == []
    assert [(r.request_id, r.result.sequence) for r in channel.await_any(0, **_NO_SHUTDOWN)] == [
        (2, 2)
    ]

    # A later request reusing the key, whose group retired on another rank, delivers.
    reused = sequence(1, None)
    reused.py_client_id = 8
    channel.publish([(1, token(reused))])
    assert [r.client_id for r in channel.await_single(1, 0, **_NO_EXECUTOR_ERROR)] == [8]
    assert 1 not in channel._ended


_NO_SHUTDOWN = {"is_shutdown": lambda: False}
_NO_EXECUTOR_ERROR = {
    **_NO_SHUTDOWN,
    "read_error": lambda: None,
    "mark_error_delivered": lambda: None,
}


def test_ended_sequence_group_retires_without_another_response() -> None:
    """A group's surviving sequence retires silently, and its key reopens once every sequence retired."""
    group = SequenceGroupState(error_sent=True, size=2)
    # A streaming step that would emit, were the group not ended.
    parent = _make_gen_only_stream_request(1, decoding_iter=20)
    parent.is_generation_only_request = False
    parent.is_disagg_context_transmission_state = False
    parent.is_disagg_context_complete_state = False
    parent.py_sequence_group = group
    executor = _make_stream_executor([parent])
    executor.should_exclude_last_generation_logits = False
    executor.force_terminate_ctx_for_partial_reuse = False
    executor._terminate_request = MagicMock()
    executor._ended_groups = {id(group): group}

    PyExecutor._handle_responses(executor)

    parent.create_response.assert_not_called()
    assert parent.state == LlmRequestState.GENERATION_COMPLETE
    executor._enqueue_responses.assert_called_once_with([])
    executor._terminate_request.assert_called_once_with(parent)
    assert executor.active_requests == []

    channel = ResponseChannel()
    channel.publish(
        [(1, LlmResponse(request_id=1, error_msg="bad grammar", ends_sequence_group=True))]
    )
    channel.await_any(0, **_NO_SHUTDOWN)
    executor._response_channel = channel
    executor.gather_all_responses = False
    executor._free_request_resources = MagicMock()
    executor._release_multimodal_resources = MagicMock()
    executor._can_release_request = MagicMock(return_value=True)

    def late_token() -> list[LlmResponse]:
        channel.publish([(1, LlmResponse(request_id=1, result=types.SimpleNamespace()))])
        return channel.await_any(0, **_NO_SHUTDOWN)

    # The parent's first termination only pauses it, which is no retirement;
    # a failed KV transfer ends it as a finish does.
    running, transfer_error = (
        LlmRequestState.GENERATION_IN_PROGRESS,
        LlmRequestState.DISAGG_TRANS_ERROR,
    )
    for request_id, is_child, finished, state, reopened in [
        (1, False, False, running, False),
        (10, True, True, running, False),
        (1, False, False, transfer_error, True),
    ]:
        PyExecutor._do_terminate_request(
            executor,
            types.SimpleNamespace(
                py_request_id=request_id,
                is_child=is_child,
                parent_request_id=1 if is_child else None,
                is_finished=finished,
                state=state,
                py_sequence_group=group,
                py_request_terminated=False,
            ),
        )
        assert bool(late_token()) is reopened
    assert executor._ended_groups == {}


@pytest.mark.parametrize("pp", [True, False])
def test_ended_group_survivor_queued_in_another_microbatch_stays(pp: bool) -> None:
    """A survivor queued in a microbatch other than the handled one is not retired yet.

    Under PP that includes one still in prefill, whose queued chunk carries no inflight id.
    """
    group = SequenceGroupState(error_sent=True, size=5)

    def survivor(request_id: int, prefilling: bool = False) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            py_request_id=request_id,
            py_sequence_group=group,
            is_disagg_context_transmission_state=False,
            is_disagg_context_complete_state=False,
            is_context_init_state=prefilling,
            state=LlmRequestState.GENERATION_IN_PROGRESS,
        )

    queued, handled, idle, prefilling = survivor(1), survivor(10), survivor(11), survivor(12, True)
    # Its context KV is still being sent: it stays until the transfer completes.
    transmitting = survivor(13)
    transmitting.is_disagg_context_transmission_state = True
    transmitting.state = LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
    executor = _make_stream_executor([queued, handled, idle, prefilling, transmitting])
    executor._ended_groups = {id(group): group}
    # Outside PP no microbatch is being handled: only request 1 has a step in flight.
    executor.inflight_req_ids = {1, 10} if pp else {1}

    survivors = PyExecutor._take_ended_group_survivors(executor, [10] if pp else None)

    staying = [queued, prefilling, transmitting] if pp else [queued, transmitting]
    assert survivors == [r for r in [handled, idle, prefilling] if r not in staying]
    assert executor.active_requests == staying
    assert queued.state == LlmRequestState.GENERATION_IN_PROGRESS
    assert transmitting.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS


def test_ended_group_key_stays_closed_for_its_staged_responses() -> None:
    """A sibling response staged before its group retired is dropped when the stage flushes afterwards."""
    group = SequenceGroupState(error_sent=True, size=2)
    channel = ResponseChannel()
    channel.publish(
        [(1, LlmResponse(request_id=1, error_msg="bad grammar", ends_sequence_group=True))]
    )
    channel.await_any(0, **_NO_SHUTDOWN)
    executor = _make_stream_executor([])
    executor._response_channel = channel
    executor.gather_all_responses = False
    executor._free_request_resources = MagicMock()
    executor._release_multimodal_resources = MagicMock()
    executor._can_release_request = MagicMock(return_value=True)
    executor._staged_responses = channel.route(
        [(1, LlmResponse(request_id=1, result=types.SimpleNamespace()))]
    )
    executor._staged_retirements = []

    for request_id, is_child in [(10, True), (1, False)]:
        PyExecutor._do_terminate_request(
            executor,
            types.SimpleNamespace(
                py_request_id=request_id,
                is_child=is_child,
                parent_request_id=1 if is_child else None,
                is_finished=True,
                py_sequence_group=group,
                py_request_terminated=False,
            ),
        )
    PyExecutor._flush_staged_responses(executor)

    assert not channel.await_any(0, **_NO_SHUTDOWN)
    channel.publish([(1, LlmResponse(request_id=1, result=types.SimpleNamespace()))])
    assert channel.await_any(0, **_NO_SHUTDOWN)


@pytest.mark.parametrize("cancel_releases", [False, True])
def test_ended_sequence_group_waits_for_an_unpinned_send(cancel_releases: bool) -> None:
    """A surviving sequence whose pipelined send reads its blocks unpinned is cancelled, and parked until it lets go."""
    request = _make_gen_only_stream_request(1, decoding_iter=20)
    request.is_generation_only_request = False
    request.is_context_only_request = True
    request.is_disagg_context_transmission_state = False
    request.is_disagg_context_complete_state = False
    request.state = LlmRequestState.CONTEXT_INIT
    group = SequenceGroupState(error_sent=True, size=2)
    request.py_sequence_group = group
    executor = _make_stream_executor([request])
    executor._ended_groups = {id(group): group}
    executor.should_exclude_last_generation_logits = False
    executor.force_terminate_ctx_for_partial_reuse = False
    executor._terminate_request = MagicMock()
    in_flight = [True]
    executor.kv_cache_transceiver = MagicMock()
    executor.kv_cache_transceiver.has_inflight_transfer.side_effect = lambda _: in_flight[0]
    executor.async_transfer_manager = MagicMock()
    executor.async_transfer_manager.requests_in_transfer.return_value = set()

    def cancel(_: object) -> bool:
        in_flight[0] = not cancel_releases
        return cancel_releases

    executor._disagg_coordinator = MagicMock()
    executor.disagg.request_cancellation.side_effect = cancel

    PyExecutor._handle_responses(executor)

    executor.disagg.request_cancellation.assert_called_once_with(request)
    if cancel_releases:
        request.create_response.assert_not_called()
        executor._terminate_request.assert_called_once_with(request)
        assert executor.active_requests == []
        assert executor._held_transfer_failures() == {}
        return
    executor._terminate_request.assert_not_called()
    assert executor.active_requests == [request]
    assert request.state == LlmRequestState.CONTEXT_INIT

    executor._handle_errors = MagicMock()
    PyExecutor._sweep_transfer_held_failures(executor)
    executor._handle_errors.assert_not_called()
    in_flight[0] = False
    PyExecutor._sweep_transfer_held_failures(executor)
    executor._handle_errors.assert_called_once_with(
        "sequence group failed", requests=[request], charge_budget=False
    )


@pytest.mark.parametrize("replicas", [None, 1, 2])
def test_inline_encoder_admission_rejects_only_incomplete_distributed_requests(replicas):
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
        MultimodalModelMixin,
        make_multimodal_encoder_model_config,
    )
    from tensorrt_llm.inputs.multimodal import (
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
        MultimodalItemMetadata,
    )
    from tensorrt_llm.llmapi.llm_args import MultimodalConfig
    from tensorrt_llm.mapping import Mapping

    config = ModelConfig(
        mapping=Mapping(world_size=2, tp_size=2),
        multimodal_config=MultimodalConfig(encoder_data_parallel_size=replicas),
    )
    make_multimodal_encoder_model_config(config)
    record = MultimodalItemMetadata([("image", 0)], output_embedding_lengths=[1])
    payloads = [
        {"image": {}, MULTIMODAL_ENCODER_ITEM_METADATA_KEY: record},
        {"image": {}},
        {"image": {}, MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata([("image", 0)])},
        {"image": {}, "video": {}, MULTIMODAL_ENCODER_ITEM_METADATA_KEY: record},
        {"multimodal_embedding": torch.ones(1, 1)},
    ]
    requests = [_make_admission_request(i) for i in range(len(payloads))]
    for request, data in zip(requests, payloads, strict=True):
        request.py_multimodal_data = data

    class Model(MultimodalModelMixin, torch.nn.Module):
        supports_mm_encoder_data_parallel = True

    model = Model()
    model.model_config = config
    executor = _make_admission_executor(torch.compile(model, backend="eager"), requests)

    admitted = PyExecutor._fetch_and_activate_new_requests(executor)

    if replicas == 2:
        assert admitted == [requests[0], requests[4]]
        errors = executor._handle_errors.call_args_list
        assert [call.kwargs["requests"] for call in errors] == [[req] for req in requests[1:4]]
        assert all("output_embedding_lengths" in call.args[0] for call in errors)
    else:
        assert admitted == requests
        executor._handle_errors.assert_not_called()


class DummyCausalLM(torch.nn.Module):
    def __init__(self, *, disable_mm_encoder: bool = True, support_mm_disagg: bool = False) -> None:
        super().__init__()
        self.model_config = ModelConfig(disable_mm_encoder=disable_mm_encoder)
        self.support_mm_disagg = support_mm_disagg


def _mm_request(
    data: dict | None,
    request_id: int = 0,
    kind: RequestType = RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION,
) -> LlmRequest:
    request = make_llm_request(request_id, kind, max_tokens=1)
    request.py_multimodal_data = data
    return request


_NO_ENCODER = "has no local multimodal encoder"


def test_raw_image_admission_follows_disable_mm_encoder() -> None:
    image = _mm_request({"image": {"pixel_values": torch.ones(1)}})
    text = _mm_request(None, request_id=1)
    local = _make_admission_executor(DummyCausalLM(disable_mm_encoder=False), [])
    local._validate_request(image)
    audio = _mm_request(
        {"audio": {"encoder_input_features": torch.ones(1), "encoder_output_len": torch.ones(1)}}
    )
    local._validate_request(audio)

    executor = _make_admission_executor(DummyCausalLM(), [image, text])
    assert PyExecutor._fetch_and_activate_new_requests(executor) == [text]
    executor._handle_errors.assert_called_once_with(
        "DummyCausalLM has no local multimodal encoder for image",
        requests=[image],
        charge_budget=False,
    )


def test_raw_audio_prefill_is_rejected_without_an_encoder() -> None:
    audio = _mm_request({"audio": {"input_audio_features": torch.ones(1, 1, 1)}})
    with pytest.raises(ValueError, match=_NO_ENCODER):
        _make_admission_executor(DummyCausalLM(), [])._validate_request(audio)


def test_attached_embeddings_need_model_support_without_an_encoder() -> None:
    request = _mm_request(
        {"multimodal_embedding": torch.ones(1, 2)}, kind=RequestType.REQUEST_TYPE_CONTEXT_ONLY
    )
    supported = DummyCausalLM(support_mm_disagg=True)
    _make_admission_executor(supported, [])._validate_request(request)
    with pytest.raises(ValueError, match="does not accept precomputed multimodal embeddings"):
        _make_admission_executor(DummyCausalLM(), [])._validate_request(request)


def test_generation_only_request_skips_encoder_admission() -> None:
    executor = _make_admission_executor(DummyCausalLM(), [])
    image = {"image": {"pixel_values": torch.ones(1)}}
    executor._validate_request(_mm_request(image, kind=RequestType.REQUEST_TYPE_GENERATION_ONLY))
    with pytest.raises(ValueError, match=_NO_ENCODER):
        executor._validate_request(_mm_request(image, kind=RequestType.REQUEST_TYPE_CONTEXT_ONLY))


def test_encoder_input_above_max_num_tokens_fails_only_that_request() -> None:
    requests = [_make_admission_request(i) for i in range(3)]
    for request, encoder_output_len in zip(requests, (16, 17, None)):
        request.try_get_encoder_output_len = lambda length=encoder_output_len: length
    executor = make_partial_executor(
        is_encoder_decoder=True,
        model_engine=types.SimpleNamespace(
            model=None, max_num_tokens=16, encoder_max_num_tokens=16
        ),
        resource_manager=Mock(
            get_request_kv_block_budgets=Mock(return_value=[]),
            get_resource_manager=Mock(return_value=None),
        ),
        _fetch_new_requests=Mock(return_value=requests),
        _configure_csa2_remote_tail=Mock(),
        _validate_token_id_range=Mock(),
        _handle_errors=Mock(),
    )

    admitted = executor._fetch_and_activate_new_requests()

    assert admitted == [requests[0], requests[2]]
    assert executor.active_requests == [requests[0], requests[2]]
    executor._handle_errors.assert_called_once()
    (error_msg,), kwargs = executor._handle_errors.call_args
    assert "The number of encoder tokens (17) exceeds the limit value (16)" in error_msg
    assert kwargs == {"requests": [requests[1]], "charge_budget": False}


def _nonfinite_logits_executor(requests: list) -> tuple[PyExecutor, list[tuple[int, LlmResponse]]]:
    responses: list[tuple[int, LlmResponse]] = []
    executor = make_partial_executor(
        active_requests=list(requests),
        _error_budget=Mock(),
        _fatal_error=None,
        _pending_transfer_responses=[],
        _pending_response_terminations=[],
        _enqueue_responses=Mock(side_effect=responses.extend),
        _terminate_request=Mock(),
        _wait_for_model_engine_input_copy=Mock(),
        _transfer_owns_request_blocks=Mock(return_value=False),
    )
    return executor, responses


def _sequence(request_id: int, parent_request_id: int | None = None) -> types.SimpleNamespace:
    return make_llm_request_stub(
        py_request_id=request_id,
        is_child=parent_request_id is not None,
        parent_request_id=parent_request_id,
        py_client_id=None,
    )


def test_nonfinite_logits_fail_only_the_flagged_request() -> None:
    requests = [_sequence(i) for i in range(3)]
    state = SampleState(requests=requests, nonfinite_requests=[requests[1]])
    executor, responses = _nonfinite_logits_executor(requests)

    executor._handle_nonfinite_logits(state)

    assert [(rid, r.error_msg) for rid, r in responses] == [(1, NONFINITE_LOGITS_ERROR)]
    assert executor.active_requests == [requests[0], requests[2]]
    executor._terminate_request.assert_called_once_with(requests[1])
    executor._error_budget.consume.assert_not_called()


@pytest.mark.parametrize("failed_step", [0, 4, 7])
def test_multistep_nonfinite_logits_fail_before_response(failed_step):
    from tensorrt_llm._torch.speculative.spec_sampler_base import SampleStateSpec, SpecSampler

    request = _sequence(4)
    request.is_dummy = False
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    executor, responses = _nonfinite_logits_executor([request])
    executor.sampler = Mock()
    executor._accumulate_spec_dec_stats = Mock()
    executor.kv_cache_manager = Mock()
    first = SampleStateSpec(
        requests=[request],
        device=Mock(),
        host=Mock(new_tokens_lens=[1], nonfinite_request_flags=torch.tensor([failed_step == 0])),
        runtime_draft_len=5,
    )
    # Each packed follow-up ends with the flag from that verify step.
    rows = torch.zeros((7, 13), dtype=torch.int32)
    rows[:, 6] = 1
    if failed_step:
        rows[failed_step - 1, -1] = 1
    executor.sampler.spec_step_fold = None
    executor.sampler._store_copies_done = None
    executor.sampler.fail_nonfinite_logits = True
    executor.sampler._copy_to_host.side_effect = torch.clone
    states = [
        first,
        *SpecSampler.multistep_samples(
            executor.sampler, first, rows, {"new_tokens_lens": torch.tensor([1])}, torch.tensor([8])
        ),
    ]

    def record_flags(state, resource_manager):
        SpecSampler._record_nonfinite_requests(executor.sampler, state)

    executor.sampler.update_requests.side_effect = record_flags
    batch = Mock(multistep_prefix=states[:-1], sample_state=states[-1])
    executor.previous_batch = batch
    executor.model_engine = Mock()
    executor.enable_iter_perf_stats = False
    executor.enable_early_first_token_response = False
    executor._take_capturable_guided_failures = Mock(return_value=None)
    batch.scheduled_requests.all_requests.return_value = [request]

    def build_responses(**kwargs):
        assert request not in executor.active_requests
        return []

    executor._handle_responses = Mock(side_effect=build_responses)
    executor._commit_overlap_samples(batch)
    executor._process_previous_batch()
    executor._handle_responses.assert_called_once()

    assert [(rid, response.error_msg) for rid, response in responses] == [
        (4, NONFINITE_LOGITS_ERROR)
    ]
    assert executor.active_requests == []
    executor._terminate_request.assert_called_once_with(request)
    executor._error_budget.consume.assert_not_called()


def test_nonfinite_logits_fail_the_sequence_group_sampled_with_it() -> None:
    parent, other = _sequence(0), _sequence(2)
    child = _sequence(1, parent_request_id=0)
    # Not in the sampled batch, e.g. still loading its prefix through a connector.
    loading_child = _sequence(3, parent_request_id=0)
    state = SampleState(requests=[parent, child, other], nonfinite_requests=[child])
    executor, _ = _nonfinite_logits_executor([parent, child, other, loading_child])
    executor._handle_errors = Mock()

    executor._handle_nonfinite_logits(state)

    executor._handle_errors.assert_called_once_with(
        NONFINITE_LOGITS_ERROR, requests=[parent, child], charge_budget=False
    )


def test_nonfinite_logits_group_is_not_handed_off_or_saved_before_it_fails() -> None:
    # The healthy parent finishes in the step its child is flagged, and fails with it.
    parent, child, other = _sequence(0), _sequence(1, parent_request_id=0), _sequence(2)
    requests = [parent, child, other]
    for request in requests:
        request.is_finished = True
    state = SampleState(requests=requests)

    def update_requests(sample_state: SampleState, resource_manager: object) -> None:
        sample_state.nonfinite_requests.append(child)

    executor, responses = _nonfinite_logits_executor(requests)
    executor.sampler = Mock(update_requests=Mock(side_effect=update_requests))
    executor._accumulate_spec_dec_stats = Mock()
    disagg = Mock()
    executor._disagg_coordinator = disagg
    executor.kv_connector_manager = Mock(capacity_only=False)
    executor.disable_overlap_scheduler = True
    executor._start_connector_async_save = Mock()

    executor._update_requests(state)
    executor._send_kv_async(requests)
    assert disagg.send_completed_context.call_args.args[0] == [other]
    executor._start_connector_async_save.assert_called_once_with(other)

    executor._handle_nonfinite_logits(state)
    # The group's error is published once, under the parent's id.
    assert [(rid, r.error_msg) for rid, r in responses] == [(0, NONFINITE_LOGITS_ERROR)]
    # The overlap batch scheduled before the failure still holds the group.
    executor._start_connector_async_save.reset_mock()
    executor._send_kv_async(requests)
    assert disagg.send_completed_context.call_args.args[0] == [other]
    executor._start_connector_async_save.assert_called_once_with(other)


def test_nonfinite_logits_groups_get_no_first_token() -> None:
    parent, child, other = _sequence(0), _sequence(1, parent_request_id=0), _sequence(2)
    batch = BatchState(
        scheduled_requests=ScheduledRequests(),
        sample_state=SampleState(requests=[parent, child, other], nonfinite_requests=[child]),
    )
    executor, _ = _nonfinite_logits_executor([parent, child, other])
    executor.capturable_guided_decoder = None

    assert executor._failed_request_ids(batch) == {0, 1}


def test_a_batch_whose_sampling_failed_has_no_nonfinite_logits() -> None:
    # _sample_async returns None after a sampling error it already handled.
    executor, responses = _nonfinite_logits_executor([_sequence(0)])
    executor.capturable_guided_decoder = None

    executor._handle_nonfinite_logits(None)

    assert responses == []
    batch = BatchState(scheduled_requests=ScheduledRequests(), sample_state=None)
    assert executor._failed_request_ids(batch) == set()


def test_update_requests_raises_corrupted_error_when_disk_kv_cache_poisoned(
    monkeypatch,
) -> None:
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CorruptedError

    req = _sequence(0)
    state = SampleState(requests=[req])
    executor, _ = _nonfinite_logits_executor([req])
    executor.sampler = Mock(update_requests=Mock())
    executor._accumulate_spec_dec_stats = Mock()
    executor._handle_errors = Mock()

    # Without a disk tier, _update_requests skips poison checks completely.
    executor._check_kv_cache_disk_poison = False
    poison_mock = Mock(return_value="copyDiskToHost: async disk read failed")
    monkeypatch.setattr(py_executor_mod, "poison_reason", poison_mock)
    executor._update_requests(state)
    poison_mock.assert_not_called()
    executor._handle_errors.assert_not_called()

    # With a disk tier enabled and poison latched, _update_requests aborts with CorruptedError
    # before _send_kv_async / response emission, without calling _handle_errors (no collective deadlock).
    executor._check_kv_cache_disk_poison = True
    with pytest.raises(CorruptedError, match="async disk read failed"):
        executor._update_requests(state)
    executor._handle_errors.assert_not_called()

    # Even if sampler.update_requests raises another error after poison is latched, CorruptedError wins.
    executor.sampler = Mock(
        update_requests=Mock(side_effect=RuntimeError("sampler saw bad logits"))
    )
    with pytest.raises(CorruptedError, match="async disk read failed"):
        executor._update_requests(state)
    executor._handle_errors.assert_not_called()

    # Non-ADP TP>1 coordinates single-rank disk poison on CPU transport before publishing results:
    # rank 0 (locally clean) observes rank 1's poison flag and aborts with CorruptedError.
    executor.sampler = Mock(update_requests=Mock())
    executor._sync_kv_cache_disk_poison_tp = True
    allgather_mock = Mock(return_value=np.array([[0], [1]], dtype=np.int64))
    executor.dist = types.SimpleNamespace(
        rank=0, tp_size=2, pp_size=1, world_size=2, tp_allgather_int64=allgather_mock
    )
    monkeypatch.setattr(py_executor_mod, "poison_reason", Mock(return_value=None))
    with pytest.raises(CorruptedError, match=r"TP peer rank\(s\) \[1\]"):
        executor._update_requests(state)
    allgather_mock.assert_called_once_with([0], prefer_cpu=True)
    executor._handle_errors.assert_not_called()

    # Single-rank sampler CorruptedError (even with poison_reason() == None) is also propagated in the TP vote.
    allgather_mock.reset_mock()
    allgather_mock.return_value = np.array([[1], [0]], dtype=np.int64)
    executor.sampler = Mock(
        update_requests=Mock(side_effect=CorruptedError("direct sampler corruption"))
    )
    with pytest.raises(CorruptedError, match="direct sampler corruption"):
        executor._update_requests(state)
    allgather_mock.assert_called_once_with([1], prefer_cpu=True)
    executor._handle_errors.assert_not_called()

    # Non-CorruptedError sampler exception on clean TP>1 logs the real exception traceback and calls _handle_errors.
    allgather_mock.reset_mock()
    allgather_mock.return_value = np.array([[0], [0]], dtype=np.int64)
    executor.sampler = Mock(
        update_requests=Mock(side_effect=RuntimeError("ordinary sampler error"))
    )
    print_exc_mock = Mock()
    monkeypatch.setattr(py_executor_mod.traceback, "print_exception", print_exc_mock)
    executor._update_requests(state)
    allgather_mock.assert_called_once_with([0], prefer_cpu=True)
    print_exc_mock.assert_called_once()
    assert print_exc_mock.call_args.args[0] is RuntimeError
    executor._handle_errors.assert_called_once_with("ordinary sampler error")
    executor._handle_errors.reset_mock()

    # Healthy TP>1 with disk tier passes cleanly after the vote and calls no error handler.
    executor.sampler = Mock(update_requests=Mock())
    allgather_mock.reset_mock()
    allgather_mock.return_value = np.array([[0], [0]], dtype=np.int64)
    executor._update_requests(state)
    allgather_mock.assert_called_once_with([0], prefer_cpu=True)
    executor._handle_errors.assert_not_called()

    # When TP poison sync is disabled (TP1 or attention DP), no TP collective is invoked.
    allgather_mock.reset_mock()
    executor._sync_kv_cache_disk_poison_tp = False
    executor._sync_kv_cache_disk_poison_cp = False
    executor._update_requests(state)
    allgather_mock.assert_not_called()

    # CP>1 (including ADP + CP>1) coordinates disk poison on CPU transport across CP peers.
    cp_allgather_mock = Mock(return_value=np.array([[0], [1]], dtype=np.int64))
    executor._sync_kv_cache_disk_poison_cp = True
    executor.dist = types.SimpleNamespace(
        rank=0, tp_size=1, cp_size=2, pp_size=1, world_size=2, cp_allgather_int64=cp_allgather_mock
    )
    with pytest.raises(CorruptedError, match=r"CP peer rank\(s\) \[1\]"):
        executor._update_requests(state)
    cp_allgather_mock.assert_called_once_with([0], prefer_cpu=True)

    # Non-ADP TP>1 + CP>1 coordinates disk poison across TP x CP peers.
    tp_cp_allgather_mock = Mock(return_value=np.array([[0], [0], [0], [1]], dtype=np.int64))
    executor._sync_kv_cache_disk_poison_tp = True
    executor._sync_kv_cache_disk_poison_cp = True
    executor.dist = types.SimpleNamespace(
        rank=0,
        tp_size=2,
        cp_size=2,
        pp_size=1,
        world_size=4,
        tp_cp_allgather_int64=tp_cp_allgather_mock,
    )
    with pytest.raises(CorruptedError, match=r"TP/CP peer rank\(s\) \[3\]"):
        executor._update_requests(state)
    tp_cp_allgather_mock.assert_called_once_with([0], prefer_cpu=True)

    # Empty diagnostic "" on a latched peer still sets the fault flag (presence,
    # not truthiness): publisher with None and peer with "" both reject before delivery.
    tp_flags: list[list[int]] = []

    def _gather_two_ranks(vals: list[int], prefer_cpu: bool = False):
        assert prefer_cpu is True
        tp_flags.append(list(vals))
        return np.array(tp_flags if len(tp_flags) == 2 else [[0], [1]], dtype=np.int64)

    empty_peer = object.__new__(PyExecutor)
    empty_peer._check_kv_cache_disk_poison = True
    empty_peer._sync_kv_cache_disk_poison_tp = True
    empty_peer._sync_kv_cache_disk_poison_cp = False
    empty_peer.sampler = Mock(update_requests=Mock())
    empty_peer._handle_errors = Mock()
    empty_peer._accumulate_spec_dec_stats = Mock()
    empty_peer._nonfinite_failing_ids = lambda _s: set()
    empty_peer.dist = types.SimpleNamespace(
        rank=1, tp_size=2, cp_size=1, pp_size=1, world_size=2, tp_allgather_int64=_gather_two_ranks
    )
    publisher = object.__new__(PyExecutor)
    publisher._check_kv_cache_disk_poison = True
    publisher._sync_kv_cache_disk_poison_tp = True
    publisher._sync_kv_cache_disk_poison_cp = False
    publisher.sampler = Mock(update_requests=Mock())
    publisher._handle_errors = Mock()
    publisher._accumulate_spec_dec_stats = Mock()
    publisher._nonfinite_failing_ids = lambda _s: set()
    publisher.dist = types.SimpleNamespace(
        rank=0, tp_size=2, cp_size=1, pp_size=1, world_size=2, tp_allgather_int64=_gather_two_ranks
    )
    # Gather actual flags from both ranks: rank 0 (None -> [0]), rank 1 ("" -> [1]).
    monkeypatch.setattr(py_executor_mod, "poison_reason", lambda: None)
    flag_pub = (
        0
        if publisher._check_kv_cache_disk_poison_after_sample(sync_stage_peers=False) is None
        else 1
    )
    monkeypatch.setattr(py_executor_mod, "poison_reason", lambda: "")
    flag_peer = (
        0
        if empty_peer._check_kv_cache_disk_poison_after_sample(sync_stage_peers=False) is None
        else 1
    )
    assert [flag_pub, flag_peer] == [0, 1]
    gathered_pair = np.array([[flag_pub], [flag_peer]], dtype=np.int64)
    publisher.dist.tp_allgather_int64 = Mock(return_value=gathered_pair)
    empty_peer.dist.tp_allgather_int64 = Mock(return_value=gathered_pair)
    monkeypatch.setattr(py_executor_mod, "poison_reason", lambda: None)
    with pytest.raises(CorruptedError, match=r"TP peer rank\(s\) \[1\]"):
        publisher._update_requests(state)
    publisher.dist.tp_allgather_int64.assert_called_once_with([0], prefer_cpu=True)
    monkeypatch.setattr(py_executor_mod, "poison_reason", lambda: "")
    with pytest.raises(CorruptedError, match=r"KV cache manager is poisoned: $"):
        empty_peer._update_requests(state)
    empty_peer.dist.tp_allgather_int64.assert_called_once_with([1], prefer_cpu=True)

    # Empty latch ("") paired with a nonempty sampler CorruptedError rethrows the
    # sampler's CorruptedError diagnostic while still voting [1] for peers.
    empty_peer.dist.tp_allgather_int64.reset_mock()
    empty_peer.sampler = Mock(
        update_requests=Mock(side_effect=CorruptedError("nonempty sampler detail"))
    )
    with pytest.raises(CorruptedError, match="nonempty sampler detail"):
        empty_peer._update_requests(state)
    empty_peer.dist.tp_allgather_int64.assert_called_once_with([1], prefer_cpu=True)

    # ADP + CP>1 _can_queue sends sentinel -2 when poisoned and raises CorruptedError
    # on EVERY participant (including readers whose TP row does not hold -2) before
    # rolling back KV or committing previous_batch.
    executor.enable_attention_dp = True
    executor._sync_kv_cache_disk_poison_tp = False
    executor._sync_kv_cache_disk_poison_cp = True
    executor.model_engine = types.SimpleNamespace(cuda_graph_runner=None)
    executor.active_requests = []
    monkeypatch.setattr(py_executor_mod, "poison_reason", lambda: "disk read failed")
    sent_votes = []

    def _fake_tp_cp_vote(vals):
        sent_votes.append(list(vals))
        return np.array([[1], [1], [1], [-2]], dtype=np.int64)

    executor.dist = types.SimpleNamespace(
        rank=3,
        tp_rank=1,
        tp_size=2,
        cp_rank=1,
        cp_size=2,
        pp_size=1,
        world_size=4,
        tp_cp_allgather_int64=_fake_tp_cp_vote,
    )
    with pytest.raises(CorruptedError, match="disk read failed"):
        executor._can_queue(ScheduledRequests())
    assert sent_votes == [[-2]]

    # Healthy reader on tp_rank=0 (outside the reporter's TP row) also raises
    # CorruptedError instead of entering rollback or previous-batch commit.
    monkeypatch.setattr(py_executor_mod, "poison_reason", lambda: None)
    executor.dist.rank = 0
    executor.dist.tp_rank = 0
    executor.dist.cp_rank = 0
    with pytest.raises(CorruptedError, match=r"TP/CP peer rank\(s\) \[3\]"):
        executor._can_queue(ScheduledRequests())


def test_communicator_tp_cp_allgather_preserves_one_arg_cp_mock() -> None:
    """tp_cp_allgather_int64 must not pass prefer_cpu when False (1-arg mock compatibility)."""
    from tensorrt_llm._torch.distributed.communicator import Distributed

    calls: list[tuple[str, tuple, dict]] = []

    class _FakeDist:
        cp_size = 2
        tp_size = 2
        tp_cp_allgather_int64 = Distributed.tp_cp_allgather_int64

        def cp_allgather_int64(self, values):
            calls.append(("cp", (list(values),), {}))
            return np.asarray([values, values], dtype=np.int64)

        def tp_allgather_int64(self, values):
            calls.append(("tp", (list(values),), {}))
            return np.asarray([values, values], dtype=np.int64)

    out = _FakeDist().tp_cp_allgather_int64([7])
    assert out.shape == (4, 1)
    assert [c[0] for c in calls] == ["cp", "tp"]


def test_overlap_multistep_harvest_votes_once_and_aligns_peer_abort(monkeypatch) -> None:
    """MultistepDecode.harvest + _commit_overlap_samples issues exactly one stage vote per batch."""
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod
    from tensorrt_llm._torch.pyexecutor.py_executor import BatchState, PyExecutor
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CorruptedError

    monkeypatch.setattr(py_executor_mod, "poison_reason", lambda: None)

    req = types.SimpleNamespace(py_request_id=10)
    prefix0 = types.SimpleNamespace(
        requests=[req],
        runtime_draft_len=1,
        nonfinite_requests=[],
        host=types.SimpleNamespace(new_tokens_lens=[2]),
    )
    prefix1 = types.SimpleNamespace(
        requests=[req],
        runtime_draft_len=1,
        nonfinite_requests=[],
        host=types.SimpleNamespace(new_tokens_lens=[1]),
    )
    final_sample = SampleState(requests=[req])

    def _make_rank(vote_rows, sampler_side_effect=None):
        ex = object.__new__(PyExecutor)
        ex._check_kv_cache_disk_poison = True
        ex._sync_kv_cache_disk_poison_tp = True
        ex._sync_kv_cache_disk_poison_cp = False
        ex.dist = types.SimpleNamespace(
            tp_allgather_int64=Mock(return_value=np.asarray(vote_rows, dtype=np.int64))
        )
        ex.sampler = Mock(update_requests=Mock(side_effect=sampler_side_effect))
        ex._handle_errors = Mock()
        ex._accumulate_spec_dec_stats = Mock()
        ex._nonfinite_failing_ids = lambda _s: set()
        ex._wait_for_model_engine_input_copy = Mock()
        ex.kv_cache_manager = Mock(release_generation_tokens=Mock())
        return ex

    # Clean 2 prefix + 1 final sample must issue exactly ONE stage vote, and
    # partial draft rejection releases unused slots cleanly.
    ex0 = _make_rank([[0], [0]])
    batch = BatchState(
        scheduled_requests=ScheduledRequests(),
        sample_state=final_sample,
        multistep_prefix=(prefix0, prefix1),
    )
    ex0._commit_overlap_samples(batch)
    ex0.dist.tp_allgather_int64.assert_called_once_with([0], prefer_cpu=True)
    ex0._handle_errors.assert_not_called()
    assert ex0.sampler.update_requests.call_count == 3
    ex0.kv_cache_manager.release_generation_tokens.assert_called_once_with(req, 1)

    # CorruptedError during a prefix sample still reaches the single stage vote
    # with bit 1 and raises CorruptedError instead of hanging peers.
    ex_err = _make_rank(
        [[1], [0]],
        sampler_side_effect=[CorruptedError("prefix disk poison")],
    )
    batch2 = BatchState(
        scheduled_requests=ScheduledRequests(),
        sample_state=final_sample,
        multistep_prefix=(prefix0, prefix1),
    )
    with pytest.raises(CorruptedError, match="prefix disk poison"):
        ex_err._commit_overlap_samples(batch2)
    ex_err.dist.tp_allgather_int64.assert_called_once_with([1], prefer_cpu=True)
    assert ex_err.sampler.update_requests.call_count == 1

    # CorruptedError raised by release_generation_tokens (cache.resize) on partial
    # draft rejection is also deferred into the single final stage vote so healthy
    # TP peers do not hang waiting for that vote.
    ex_rel = _make_rank([[1], [0]])
    ex_rel.kv_cache_manager.release_generation_tokens.side_effect = CorruptedError(
        "resize poisoned on release"
    )
    batch3 = BatchState(
        scheduled_requests=ScheduledRequests(),
        sample_state=final_sample,
        multistep_prefix=(prefix0, prefix1),
    )
    with pytest.raises(CorruptedError, match="resize poisoned on release"):
        ex_rel._commit_overlap_samples(batch3)
    ex_rel.dist.tp_allgather_int64.assert_called_once_with([1], prefer_cpu=True)
    ex_rel.kv_cache_manager.release_generation_tokens.assert_called_once_with(req, 1)

    # MultistepDecode.launch with a sample CorruptedError votes -1 in the readiness
    # allgather so healthy TP peers also abort synchronously instead of hanging.
    from tensorrt_llm._torch.pyexecutor.multistep_decode import MultistepDecode

    ex_launch = _make_rank([[-1], [1]])
    with pytest.raises(CorruptedError, match="sample alloc poisoned"):
        MultistepDecode.launch(
            ex_launch,
            req,
            {},
            None,
            7,
            local_corrupted_error=CorruptedError("sample alloc poisoned"),
        )
    ex_launch.dist.tp_allgather_int64.assert_called_once_with([-1], prefer_cpu=True)
    ex_launch.kv_cache_manager.release_generation_tokens.assert_not_called()

    # MultistepDecode.launch fallback release CorruptedError on one TP rank is
    # synchronized so all ranks abort with CorruptedError instead of peers returning [].
    from tensorrt_llm._torch.pyexecutor import multistep_decode as md_mod

    monkeypatch.setattr(md_mod, "poison_reason", lambda: None)
    for fail_rank1 in (True, False):
        r1_rows: list[list[int]] = []
        r0_rows: list[list[int]] = []
        r1_events: list[str] = []
        r0_events: list[str] = []

        def _make_launch_rank(rank: int, events: list[str], rows_out: list[list[int]], peer_rows):
            ex_lr = _make_rank([[0], [0]])
            ex_lr._wait_for_model_engine_input_copy = Mock(
                side_effect=lambda: events.append("input_copy_wait")
            )

            def _rel(r_arg, n_arg):
                events.append(f"release:{r_arg.py_request_id}:{n_arg}")
                if fail_rank1 and rank == 1:
                    raise CorruptedError("launch rollback poisoned")

            ex_lr.kv_cache_manager.release_generation_tokens = Mock(side_effect=_rel)

            def _ag(vals: list[int], prefer_cpu: bool = False):
                assert prefer_cpu is True
                idx = len(rows_out)
                row = list(vals)
                rows_out.append(row)
                events.append(f"ag{idx}:{row}")
                if rank == 1:
                    return np.array([[0], row], dtype=np.int64)
                return np.array([row, peer_rows[idx]], dtype=np.int64)

            ex_lr.dist.tp_allgather_int64 = Mock(side_effect=_ag)
            return ex_lr

        ex_r1 = _make_launch_rank(1, r1_events, r1_rows, None)
        if fail_rank1:
            with pytest.raises(CorruptedError, match="launch rollback poisoned"):
                MultistepDecode.launch(ex_r1, req, {}, None, 7)
            assert r1_rows == [[0], [1]]
        else:
            assert MultistepDecode.launch(ex_r1, req, {}, None, 7) == []
            assert r1_rows == [[0], [0]]
        assert r1_events == [
            "ag0:[0]",
            "input_copy_wait",
            f"release:{req.py_request_id}:7",
            f"ag1:{r1_rows[1]}",
        ]

        ex_r0 = _make_launch_rank(0, r0_events, r0_rows, r1_rows)
        if fail_rank1:
            with pytest.raises(CorruptedError, match="peer|poison|rank 1"):
                MultistepDecode.launch(ex_r0, req, {}, None, 7)
        else:
            assert MultistepDecode.launch(ex_r0, req, {}, None, 7) == []
        assert r0_rows == [[0], [0]]
        assert r0_events == [
            "ag0:[0]",
            "input_copy_wait",
            f"release:{req.py_request_id}:7",
            "ag1:[0]",
        ]

    # Mixed readiness [[1], [0]]: rank 0 not graph-ready still participates in rollback
    # vote after peer's readiness 1 fails consensus.
    mixed_rows: list[list[int]] = []
    ex_mixed = _make_rank([[0], [0]])

    def _mixed_ag(vals: list[int], prefer_cpu: bool = False):
        assert prefer_cpu is True
        idx = len(mixed_rows)
        mixed_rows.append(list(vals))
        return np.array([[1], list(vals)] if idx == 0 else [[0], list(vals)], dtype=np.int64)

    ex_mixed.dist.tp_allgather_int64 = Mock(side_effect=_mixed_ag)
    assert MultistepDecode.launch(ex_mixed, req, {}, None, 7) == []
    assert mixed_rows == [[0], [0]]

    # TP4 MultistepDecode.admit under disk sync: (1) previous=prefill with [1,1,1,0]
    # still votes and aligns to False; (2) decode -> [0,0,0,0] -> previous=None ->
    # [1,1,1,0] still votes and aligns to False; (3) [1,0,1,1] where rank 3 rollback
    # release raises CorruptedError propagates CorruptedError to every TP rank.
    import concurrent.futures
    import threading

    def _run_tp4_admit(make_step):
        barrier = threading.Barrier(4, timeout=3.0)
        rows: list[list[int] | None] = [None] * 4

        def _allgather(rank_idx: int, vals: list[int], prefer_cpu: bool = False):
            assert prefer_cpu is True
            rows[rank_idx] = list(vals)
            barrier.wait(timeout=5.0)
            snap = np.array([list(r) for r in rows], dtype=np.int64)
            barrier.wait(timeout=5.0)
            return snap

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(make_step, r, _allgather) for r in range(4)]
            return [f.result() for f in futs]

    req_admit = types.SimpleNamespace(py_request_id=9, context_chunk_size=0)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.multistep_decode._eligible_request",
        lambda _r: True,
    )
    prev_prefill = types.SimpleNamespace(
        scheduled_requests=types.SimpleNamespace(context_requests=[req_admit]),
        multistep_prefix=(),
        sample_state=SampleState(requests=[req_admit]),
    )
    prev_decode = types.SimpleNamespace(
        scheduled_requests=types.SimpleNamespace(context_requests=[]),
        multistep_prefix=(),
        sample_state=SampleState(requests=[req_admit]),
    )

    def _gen_batch(include_req: bool) -> ScheduledRequests:
        batch = ScheduledRequests()
        if include_req:
            batch.append_generation_request(req_admit)
        return batch

    # Case 1: previous=prefill, can_queue=[1,1,1,0] -> all 4 vote and return (False, 0).
    def _case_prefill(rank_idx: int, ag):
        ex = object.__new__(PyExecutor)
        ex._check_kv_cache_disk_poison = True
        ex._sync_kv_cache_disk_poison_tp = True
        ex._sync_kv_cache_disk_poison_cp = False
        ex.previous_batch = prev_prefill
        ex.dist = types.SimpleNamespace(
            tp_allgather_int64=lambda v, prefer_cpu=False: ag(rank_idx, v, prefer_cpu)
        )
        pol = MultistepDecode()
        pol.reserve = Mock(return_value=42)
        ok = rank_idx != 3
        batch = _gen_batch(ok)
        res = pol.admit(ex, batch, ok)
        pol.reserve.assert_not_called()
        return res, pol.retry_pending

    assert _run_tp4_admit(_case_prefill) == [((False, 0), True)] * 4

    # Case 2: decode -> [0,0,0,0] -> harvest sets previous=None -> [1,1,1,0] -> all 4 vote.
    policies = [MultistepDecode() for _ in range(4)]
    for pol in policies:
        pol.reserve = Mock(return_value=0)

    def _case_empty_then_skew(rank_idx: int, ag):
        ex = object.__new__(PyExecutor)
        ex._check_kv_cache_disk_poison = True
        ex._sync_kv_cache_disk_poison_tp = True
        ex._sync_kv_cache_disk_poison_cp = False
        ex.previous_batch = prev_decode
        ex.dist = types.SimpleNamespace(
            tp_allgather_int64=lambda v, prefer_cpu=False: ag(rank_idx, v, prefer_cpu)
        )
        pol = policies[rank_idx]
        r1 = pol.admit(ex, ScheduledRequests(), False)
        ex.previous_batch = None
        ok2 = rank_idx != 3
        r2 = pol.admit(ex, _gen_batch(ok2), ok2)
        return r1, r2, pol.retry_pending

    assert _run_tp4_admit(_case_empty_then_skew) == [((False, 0), (False, 0), True)] * 4

    # Case 3: [1,0,1,1] with reservations on ranks 0,2,3 and rank 3 release CorruptedError
    # -> every rank raises CorruptedError synchronously.
    def _case_release_corrupt(rank_idx: int, ag):
        ex = object.__new__(PyExecutor)
        ex._check_kv_cache_disk_poison = True
        ex._sync_kv_cache_disk_poison_tp = True
        ex._sync_kv_cache_disk_poison_cp = False
        ex.previous_batch = prev_decode
        ex._wait_for_model_engine_input_copy = Mock()
        ex.kv_cache_manager = Mock(
            release_generation_tokens=Mock(
                side_effect=CorruptedError("rank3 rollback poisoned") if rank_idx == 3 else None
            )
        )
        ex.dist = types.SimpleNamespace(
            tp_allgather_int64=lambda v, prefer_cpu=False: ag(rank_idx, v, prefer_cpu)
        )
        pol = MultistepDecode()
        pol.reserve = Mock(return_value=42 if rank_idx != 1 else 0)
        ok = rank_idx != 1
        batch = _gen_batch(ok)
        try:
            pol.admit(ex, batch, ok)
            return "returned"
        except CorruptedError as err:
            return str(err)

    release_outcomes = _run_tp4_admit(_case_release_corrupt)
    assert "rank3 rollback poisoned" in release_outcomes[3]
    for r in (0, 1, 2):
        assert "TP peer rank(s) [3]" in release_outcomes[r]

    # _commit_overlap_samples preserves 1-arg _update_requests(sample_state)
    # calls expected by control/rebalance/guided-decoder retire stand-ins.
    ex_default = object.__new__(PyExecutor)
    seen_calls = []

    def _one_arg_update(sample_state):
        seen_calls.append(sample_state)

    ex_default._update_requests = _one_arg_update
    ex_default._commit_overlap_samples(
        BatchState(scheduled_requests=ScheduledRequests(), sample_state=final_sample)
    )
    assert seen_calls == [final_sample]


def test_pre_forward_stage_disk_error_sync_aligns_schedule_and_carried_errors(
    monkeypatch,
) -> None:
    """_sync_stage_disk_error_before_forward aligns DiskPageFailedError and carried CorruptedError."""
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CorruptedError, DiskPageFailedError

    monkeypatch.setattr(py_executor_mod, "poison_reason", lambda: None)

    def _make_exec(vote_rows):
        ex = object.__new__(PyExecutor)
        ex._check_kv_cache_disk_poison = True
        ex._sync_kv_cache_disk_poison_tp = True
        ex._sync_kv_cache_disk_poison_cp = False
        ex._is_kv_manager_v2 = True
        ex._pending_disk_error = None
        ex._revert_unexecuted_alloc = Mock()
        ex.dist = types.SimpleNamespace(
            tp_allgather_int64=Mock(return_value=np.asarray(vote_rows, dtype=np.int64))
        )
        return ex

    batch = types.SimpleNamespace(batch_size=1)

    # Peer rank 1 hit DiskPageFailedError in schedule: healthy rank 0 reverts
    # its unexecuted V2 KV allocation and raises DiskPageFailedError before forward.
    ex_healthy = _make_exec([[0], [2]])
    with pytest.raises(DiskPageFailedError, match="peer rank\\(s\\) \\[1\\]"):
        ex_healthy._sync_stage_disk_error_before_forward(batch)
    ex_healthy.dist.tp_allgather_int64.assert_called_once_with([0], prefer_cpu=True)
    ex_healthy._revert_unexecuted_alloc.assert_called_once_with(batch)

    ex_healthy._revert_unexecuted_alloc.side_effect = CorruptedError("rollback failed")
    with pytest.raises(CorruptedError, match="rollback failed"):
        ex_healthy._sync_stage_disk_error_before_forward(batch)
    assert ex_healthy._unaligned_disk_fatal is True

    # Failing rank 1 carries DiskPageFailedError, votes [2], and re-raises it.
    ex_failed = _make_exec([[0], [2]])
    ex_failed._pending_disk_error = DiskPageFailedError("prior disk write failed")
    with pytest.raises(DiskPageFailedError, match="prior disk write failed"):
        ex_failed._sync_stage_disk_error_before_forward(None)
    ex_failed.dist.tp_allgather_int64.assert_called_once_with([2], prefer_cpu=True)
    assert ex_failed._pending_disk_error is None

    # Carried CorruptedError (e.g. from previous iteration's sample/commit) wins
    # over a peer's DiskPageFailedError so all ranks raise CorruptedError together.
    ex_corrupt_peer = _make_exec([[2], [1]])
    ex_corrupt_peer._pending_disk_error = DiskPageFailedError("local preflight")
    with pytest.raises(CorruptedError, match="peer rank\\(s\\) \\[1\\]"):
        ex_corrupt_peer._sync_stage_disk_error_before_forward(batch)
    ex_corrupt_peer.dist.tp_allgather_int64.assert_called_once_with([2], prefer_cpu=True)
    ex_corrupt_peer._revert_unexecuted_alloc.assert_called_once_with(batch)

    # Control request and KV pool rebalance slow paths also settle carried disk
    # errors before retiring/consuming an asymmetric previous_batch.
    ex_ctrl = _make_exec([[0], [1]])
    ex_ctrl.control_requests = [types.SimpleNamespace(control_requires_drain=False, control_id=1)]
    ex_ctrl._retire_inflight_batch_for_control = Mock()
    with pytest.raises(CorruptedError, match="peer rank\\(s\\) \\[1\\]"):
        ex_ctrl._handle_control_request()
    ex_ctrl.dist.tp_allgather_int64.assert_called_once_with([0], prefer_cpu=True)
    ex_ctrl._retire_inflight_batch_for_control.assert_not_called()

    ex_rebal = _make_exec([[0], [1]])
    ex_rebal._agreed_need_adjustment = Mock(return_value=True)
    ex_rebal._consume_previous_batch_for_rebalance = Mock()
    with pytest.raises(CorruptedError, match="peer rank\\(s\\) \\[1\\]"):
        ex_rebal._maybe_rebalance_kv_pools()
    ex_rebal.dist.tp_allgather_int64.assert_called_once_with([0], prefer_cpu=True)
    ex_rebal._consume_previous_batch_for_rebalance.assert_not_called()

    # Bare instances and Mock(spec=PyExecutor) keep stage sync strictly off.
    # When no error is pending, _publish_responses_and_terminate publishes merged
    # and batch responses FIRST and lets cleanup CorruptedError escape cleanly
    # (never leaving a rank-local _pending_disk_error across idle fetch/balance).
    assert (object.__new__(PyExecutor)._has_stage_disk_poison_sync is True) is False
    assert (Mock(spec=PyExecutor)._has_stage_disk_poison_sync is True) is False
    ex_pub = _make_exec([[0], [0]])
    ex_pub._merged_transfer_flush = ([(1, "transfer")], ["merged_req"])
    ex_pub._gather_and_publish_responses = Mock()
    ex_pub._terminate_request = Mock(side_effect=CorruptedError("poisoned on merged close"))
    with pytest.raises(CorruptedError, match="merged close"):
        ex_pub._publish_responses_and_terminate([(2, "batch")], ["batch_req"])
    ex_pub._gather_and_publish_responses.assert_called_once_with([(1, "transfer"), (2, "batch")])
    assert ex_pub._pending_disk_error is None

    # Fatal rollback CorruptedError during a peer DiskPageFailedError must not be
    # swallowed and replaced by a page refusal.
    ex_rb = _make_exec([[0], [2]])
    ex_rb._revert_unexecuted_alloc = Mock(side_effect=CorruptedError("fatal rollback"))
    with pytest.raises(CorruptedError, match="fatal rollback"):
        ex_rb._sync_stage_disk_error_before_forward(batch)

    # Pre-response CorruptedError pairing via _enqueue_responses([]) also
    # defers a CorruptedError raised by merged transfer request termination,
    # preserving the first error for its check.
    ex_pre = _make_exec([[0], [0]])
    ex_pre._pending_disk_error = CorruptedError("pre-response")
    ex_pre._merged_transfer_flush = ([(3, "transfer")], ["merged_req"])
    ex_pre._gather_and_publish_responses = Mock()
    ex_pre._terminate_request = Mock(side_effect=CorruptedError("poisoned during pair"))
    ex_pre._enqueue_responses([])
    ex_pre._gather_and_publish_responses.assert_called_once_with([(3, "transfer")])
    assert "pre-response" in str(ex_pre._pending_disk_error)

    # Stand-in objects without _has_stage_disk_poison_sync or the disk-poison
    # helper keep the default no-disk path untouched.
    standin_events: list[tuple[str, object]] = []
    ns = types.SimpleNamespace(
        _merged_transfer_flush=([(4, "transfer")], ["merged_req"]),
        _gather_and_publish_responses=lambda r: standin_events.append(("gather", list(r))),
        _terminate_request=lambda req: standin_events.append(("term", req)),
        _terminate_requests=lambda reqs: standin_events.append(("terms", list(reqs))),
    )
    ns._enqueue_responses = types.MethodType(PyExecutor._enqueue_responses, ns)
    PyExecutor._publish_responses_and_terminate(ns, [(5, "batch")], ["batch_req"])
    assert standin_events == [
        ("gather", [(4, "transfer"), (5, "batch")]),
        ("term", "merged_req"),
        ("terms", ["batch_req"]),
    ]


def _make_barrier_allgather(num_ranks: int, *, on_vote=None, timeout: float = 3.0):
    """Build a double-barrier multi-rank int64 allgather factory for thread-based rank tests."""
    barrier = threading.Barrier(num_ranks, timeout=timeout)
    rows: list[list[int] | None] = [None] * num_ranks

    def _ag_for(rank: int):
        def _ag(vals, prefer_cpu=False):
            rows[rank] = list(vals)
            barrier.wait(timeout=timeout)
            snap = np.array([list(r) for r in rows], dtype=np.int64)
            barrier.wait(timeout=timeout)
            if on_vote is not None:
                on_vote(rank, list(vals), snap)
            return snap

        return _ag

    return _ag_for


def _make_pp_disk_poison_ring(
    num_stages: int,
    *,
    iter_id: int = 7,
    microbatch_id: int = 1,
    num_handles: int = 3,
):
    """Build an in-memory point-to-point PP ring of minimal PyExecutor + BatchStatePP instances."""
    from queue import Queue

    from tensorrt_llm._torch.pyexecutor.py_executor import BatchStatePP, PyExecutor

    mailboxes: dict[tuple[int, int, int], list] = {}
    executors: list[PyExecutor] = []
    batches: list[BatchStatePP] = []
    for stage in range(num_stages):
        ex = object.__new__(PyExecutor)
        ex._check_kv_cache_disk_poison = True
        ex._sync_kv_cache_disk_poison_tp = False
        ex._sync_kv_cache_disk_poison_cp = False
        ex.enable_attention_dp = False
        ex._beam_relay_stream = None
        ex.send_disk_poison_handles = [None] * num_handles
        ex.send_handles = [None] * num_handles
        ex.executed_batch_response_queue = Queue()
        ex.wait_on_pp_send_handles = lambda _handles, _mb: None
        ex._take_capturable_guided_failures = lambda _b: []
        ex.sampler = Mock(prepare_pp_relay=Mock())

        def _make_dist(rank: int):
            def _isend(obj, dest, tag):
                mailboxes.setdefault((rank, dest, int(tag)), []).append(obj)
                return Mock()

            def _recv(src, tag):
                return mailboxes[(src, rank, int(tag))].pop(0)

            return types.SimpleNamespace(
                rank=rank,
                pp_rank=rank,
                pp_size=num_stages,
                tp_size=1,
                cp_size=1,
                is_first_pp_rank=(rank == 0),
                is_last_pp_rank=(rank == num_stages - 1),
                is_second_last_pp_rank=(rank == num_stages - 2),
                prev_pp_rank=(rank - 1) % num_stages,
                next_pp_rank=(rank + 1) % num_stages,
                isend_object=_isend,
                recv_object=_recv,
            )

        ex.dist = _make_dist(stage)
        req = types.SimpleNamespace(
            py_result=Mock(get_diff=Mock(return_value={}), reset_diff=Mock(), apply_diff=Mock())
        )
        batches.append(
            BatchStatePP(
                scheduled_requests=ScheduledRequests(),
                sample_state=SampleState(requests=[req]),
                iter_id=iter_id,
                microbatch_id=microbatch_id,
            )
        )
        executors.append(ex)
    return executors, batches, mailboxes


def _make_stage_disk_sync_harness(
    monkeypatch,
    num_ranks: int,
    *,
    cp: bool = False,
    stage_disk_sync: bool = True,
    on_vote=None,
    barrier_timeout: float = 3.0,
):
    """Build a minimal multi-rank PyExecutor factory and barrier allgather for stage-disk-sync tests."""
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod

    monkeypatch.setattr(py_executor_mod.torch.cuda, "set_device", lambda *_: None)
    monkeypatch.setattr(py_executor_mod, "CUASSERT", lambda *_: None)
    monkeypatch.setattr(
        py_executor_mod, "cudart", types.SimpleNamespace(cudaSetDevice=lambda *_: 0)
    )
    monkeypatch.setattr(py_executor_mod, "poison_reason", lambda: None)

    traces: list[list[str]] = [[] for _ in range(num_ranks)]

    def _record_vote(rank: int, vals: list[int], snap: np.ndarray) -> None:
        if on_vote is not None:
            on_vote(rank, vals, snap, traces[rank])
        else:
            traces[rank].append(f"{'cp' if cp else 'tp'}:{vals[0]}")

    ag_for = _make_barrier_allgather(num_ranks, on_vote=_record_vote, timeout=barrier_timeout)

    def _make_executor(rank: int, *, defer_kv_close: bool = False, adp: bool = False):
        ex = object.__new__(PyExecutor)
        ex.device_id = rank
        ex._profiler = lambda: nullcontext(lambda: None)
        ex._overlap_loop_stream_scope = lambda: nullcontext()
        ex._postlaunch_admission_scope = lambda: nullcontext()
        ex._executor_events = None
        ex._multistep = None
        ex._r0_io_gate = None
        ex.hang_detector = MagicMock()
        ex.is_benchmark_disagg = False
        ex.enable_iter_perf_stats = False
        ex._resource_governor_enabled = False
        ex._is_kv_manager_v2 = True
        ex._defer_generation_only_release = defer_kv_close
        ex._can_pause_for_rebalance = lambda: False
        ex._packed_sync_enabled = False
        ex._disagg_coordinator = types.SimpleNamespace(
            handle_errors_synced=lambda: False,
            completed_gen_receives=lambda batch: [],
            handle_timeouts_synced=lambda: None,
            check_transfer_timeouts=lambda **_: None,
            start_deferred_gen_receives=lambda **_: None,
            reap_context_sends=lambda *_: None,
            pace_idle=lambda: None,
        )
        ex.gather_all_responses = False
        ex.enable_attention_dp = adp
        ex._mm_encoder_item_scheduling_enabled = False
        ex.kv_connector_manager = None
        ex._kv_connector_start_batch = lambda _b: (True, True)
        ex._kv_connector_terminate_requests = lambda: None
        ex.kv_cache_transceiver = None
        ex.sampler = types.SimpleNamespace(update_requests=lambda *_a, **_kw: None)
        ex.guided_decoder = None
        ex.capturable_guided_decoder = None
        ex.drafter = None
        ex.use_spec_decode = False
        ex._is_warmup = False
        ex.is_warmup = False
        ex.is_shutdown = False
        ex.speculation_gate = None
        ex.iter_counter = 0
        ex.active_requests = [Mock()]
        ex._check_kv_cache_disk_poison = stage_disk_sync
        ex._sync_kv_cache_disk_poison_tp = stage_disk_sync and not cp
        ex._sync_kv_cache_disk_poison_cp = stage_disk_sync and cp
        ex._pending_disk_error = None
        ex._pending_transfer_responses = []
        ex._pending_response_terminations = []
        ex._merged_transfer_flush = None
        ex._deferred_forward_error_msg = None
        ex._last_forward_step_failed = False
        ex._last_forward_step_completed_gpu_forward = True
        ex.enable_early_first_token_response = False
        ex.enable_kv_cache_events = False
        ex.enable_joint_kv_cache_reuse = False
        ex._intake_window = threading.Event()
        ex._staged_responses = []
        ex._staged_retirements = []
        ex._staged_at = 0
        ex._loop_iteration = 0
        ex.client_io_during_gpu_wait = False
        ex._stage_responses_enabled = False
        ex.previous_batch = None
        ag = ag_for(rank)
        ex.dist = types.SimpleNamespace(
            rank=rank,
            pp_size=1,
            tp_size=num_ranks,
            cp_size=num_ranks if cp else 1,
            world_size=num_ranks,
            has_pp=False,
            is_first_pp_rank=True,
            is_last_pp_rank=True,
            tp_allgather_int64=ag,
            cp_allgather_int64=ag,
        )
        ex.kv_cache_manager = types.SimpleNamespace(
            enable_deferred_close=lambda *a, **kw: None,
            flush_deferred_closes=lambda: None,
            prepare_expect_snapshot_points=lambda *_a, **_kw: None,
        )
        ex._stage_begin = lambda: None
        ex._stage_mark = lambda *_a, **_kw: None
        ex._stage_end = lambda *_: None
        ex._wait_for_model_engine_input_copy = lambda: None
        ex._run_postlaunch_admission = lambda: None
        ex._flush_pending_transfer_responses = lambda **_: None
        ex._check_benchmark_disagg_gate = lambda _b, _cf: (_cf, False)
        ex._terminate_recompute_paused_requests = lambda _b: None
        ex._pause_recompute_paused_requests = lambda _b: None
        ex._can_queue = lambda _b: (True, True)
        ex._release_unused_connector_reservations = lambda _b=None: None
        ex._prepare_disagg_gen_transmission_complete = lambda _b: None
        ex._handle_dynamic_draft_len = lambda _b: None
        ex._maybe_record_hang_diagnostic_phase = lambda *_a, **_kw: None
        ex._finalize_adp_dummy_allocation = lambda _cq: None
        ex._commit_kv_cache_stats = lambda _b: None
        ex._adp_clear_packed_sync_state = lambda: None
        ex._flush_iter_stats_synced = lambda: None
        ex._report_unprocessed_context = lambda _p: None
        ex._process_close_out_iter_stats = lambda *_: None
        ex._maybe_emit_quiescent_stats = lambda **_: None
        ex._update_generation_requests_that_will_complete_next_iteration = lambda _g: None
        ex._take_pending_new_active_requests = lambda stats: stats
        ex.resource_manager = types.SimpleNamespace(
            resource_managers={},
            prepare_resources=lambda _b: None,
            update_resources=lambda *_, **__: None,
        )
        ex.perf_manager = types.SimpleNamespace(
            enabled=False,
            create_timing_events=lambda: (None, None, None),
            record_perf_events=lambda *_: nullcontext(None),
            compute_batch_gpu_times=lambda *_: None,
            release_forward_timing_events=lambda *_: None,
        )
        ex._step_scope = lambda _b: nullcontext()
        ex._prime_dwdp = lambda: None
        ex._capturable_guided_batch_id = lambda: None
        ex._maybe_prefetch_next_iter_mm_encoders = lambda _b: None
        ex._forward_step = lambda _b, *_a, **_kw: {"logits": None}
        ex._sample_async = lambda _b, _o: SampleState(requests=[])
        ex._update_v2_context_resources = lambda _b: None
        ex._update_v2_generation_resources = lambda _b: None
        ex._send_kv_async = lambda _r: None
        ex._handle_nonfinite_logits = lambda _ss: None
        ex._handle_capturable_guided_decoder_errors = lambda *_: None
        ex._handle_guided_decoder_errors = lambda *_: None
        ex._update_request_states = lambda _b: None
        ex._handle_canceled_requests = lambda: None
        ex._handle_responses = lambda *_a, **_kw: []
        ex._enqueue_responses = lambda _r: None
        ex._flush_staged_responses = lambda: None
        ex.model_engine = types.SimpleNamespace(
            attn_metadata=None, kv_cache_dtype_byte_size=2, is_spec_decode=False
        )
        return ex

    return _make_executor, traces


def test_pp_disk_poison_settles_across_all_stages_before_publish(monkeypatch) -> None:
    """PP>1 aggregates disk KV poison 0 -> ... -> L-1 and returns it before pp_rank 0 publishes."""
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod
    from tensorrt_llm._torch.pyexecutor.pp_utils import PPCommTag
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CorruptedError

    for poisoned_stage in (0, 1, 2):
        executors, batches, _ = _make_pp_disk_poison_ring(3, iter_id=7, microbatch_id=1)

        # Stage 1.2: settle poison along 0 -> 1 -> 2.
        for stage in range(3):
            reason = f"disk read failed on stage {stage}" if stage == poisoned_stage else None
            monkeypatch.setattr(py_executor_mod, "poison_reason", lambda r=reason: r)
            executors[stage]._settle_pp_disk_poison(batches[stage])
            assert batches[stage].disk_poison_settled is True

        assert batches[2].disk_poison_error == f"disk read failed on stage {poisoned_stage}"

        # Stage 2: return ring 2 -> 0 -> 1 carries disk_poison_error without calling prepare_pp_relay.
        for stage in (2, 0, 1):
            reason = f"disk read failed on stage {stage}" if stage == poisoned_stage else None
            monkeypatch.setattr(py_executor_mod, "poison_reason", lambda r=reason: r)
            executors[stage]._ring_broadcast_sample_state(batches[stage])
        executors[2].sampler.prepare_pp_relay.assert_not_called()

        # Stage 3: every stage (especially pp_rank == 0) aborts with CorruptedError before publishing.
        for stage in range(3):
            monkeypatch.setattr(py_executor_mod, "poison_reason", lambda: None)
            delivered = executors[stage].executed_batch_response_queue.get_nowait()
            with pytest.raises(CorruptedError, match=f"disk read failed on stage {poisoned_stage}"):
                executors[stage]._handle_executed_batch(delivered)
            assert int(PPCommTag.DISK_POISON) == 20004


def test_pp_disk_poison_settled_isolation_empty_reason_and_adp_column_sync(monkeypatch) -> None:
    """Verify settled verdict isolation from late poison, empty '' diagnostic, and PP+ADP column sync."""
    from queue import Queue

    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod
    from tensorrt_llm._torch.pyexecutor.py_executor import BatchStatePP, PyExecutor
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CorruptedError

    # 1) Empty "" upstream diagnostic on stage 0 is preserved through settlement,
    # return ring, and consumer without being discarded by `or`.
    stages, batches, _ = _make_pp_disk_poison_ring(3, iter_id=1, microbatch_id=0, num_handles=2)

    for stage in range(3):
        monkeypatch.setattr(
            py_executor_mod, "poison_reason", lambda s=stage: "" if s == 0 else None
        )
        stages[stage]._settle_pp_disk_poison(batches[stage])
    assert batches[2].disk_poison_error == ""
    for stage in (2, 0, 1):
        monkeypatch.setattr(py_executor_mod, "poison_reason", lambda: None)
        stages[stage]._ring_broadcast_sample_state(batches[stage])
    stages[2].sampler.prepare_pp_relay.assert_not_called()
    for stage in range(3):
        delivered = stages[stage].executed_batch_response_queue.get_nowait()
        assert delivered.disk_poison_error == ""
        with pytest.raises(CorruptedError, match=r"KV cache manager is poisoned: $"):
            stages[stage]._handle_executed_batch(delivered)

    # 2) Cleanly settled microbatch 0 must NOT be polluted by late microbatch 1 poison
    # in _ring_broadcast_sample_state or _handle_executed_batch (beam=2 TP2 allgather
    # stays aligned and a real sampler exception is not suppressed by late poison).
    clean_batch = BatchStatePP(
        scheduled_requests=ScheduledRequests(),
        sample_state=SampleState(requests=[]),
        iter_id=2,
        microbatch_id=0,
    )
    clean_batch.disk_poison_settled = True
    clean_batch.disk_poison_error = None
    ex_last = stages[2]
    ex_last.sampler.prepare_pp_relay.reset_mock()
    monkeypatch.setattr(py_executor_mod, "poison_reason", lambda: "late mb1 poison")
    ex_last._ring_broadcast_sample_state(clean_batch)
    ex_last.sampler.prepare_pp_relay.assert_called_once()
    assert clean_batch.disk_poison_error is None

    # Consumer with beam=2 and TP=2 enters tp_cp_allgather and does not suppress
    # sampler RuntimeError even though poison_reason() is now set by a later batch.
    consumer = object.__new__(PyExecutor)
    consumer._check_kv_cache_disk_poison = True
    consumer._sync_kv_cache_disk_poison_tp = True
    consumer._sync_kv_cache_disk_poison_cp = False
    consumer.enable_attention_dp = False
    consumer.max_beam_width = 2
    consumer._is_kv_manager_v2 = False
    consumer.speculation_gate = None
    consumer.kv_cache_transceiver = None
    consumer.enable_kv_cache_events = False
    consumer.enable_iter_perf_stats = False
    consumer.perf_manager = types.SimpleNamespace(compute_batch_gpu_times=Mock())
    consumer._handle_nonfinite_logits = Mock()
    consumer._handle_capturable_guided_decoder_errors = Mock()
    consumer._handle_canceled_requests = Mock()
    consumer._handle_responses = Mock(return_value=[])
    consumer._flush_pending_transfer_responses = Mock()
    consumer._commit_kv_cache_stats = Mock()
    consumer._remove_inflight_ids = Mock()
    consumer._handle_errors = Mock()
    consumer._accumulate_spec_dec_stats = Mock()
    consumer._nonfinite_failing_ids = lambda _s: set()
    consumer.model_engine = types.SimpleNamespace(attn_metadata=None, kv_cache_dtype_byte_size=2.0)
    consumer.resource_manager = Mock()
    consumer.active_requests = []
    consumer._disagg_pp_termination_handler = None
    consumer.sampler = Mock(update_requests=Mock(side_effect=RuntimeError("real sampler bug")))
    consumer.dist = types.SimpleNamespace(
        tp_size=2,
        cp_size=1,
        tp_cp_allgather=Mock(return_value=[None, None]),
    )
    consumer._handle_executed_batch(clean_batch)
    consumer.dist.tp_cp_allgather.assert_called_once_with(None, small_payload=True)
    consumer._handle_errors.assert_called_once_with("real sampler bug")

    # 3) PP2 x TP2 x CP1 + ADP (beam=1): column 0 (ranks 0, 2) has dummy/clean
    # work while column 1 (ranks 1, 3) has a settled fault on rank 3 (both nonempty and "").
    # Last stage exchanges column verdicts on executor thread before relay handoff, so
    # all 4 ranks raise CorruptedError before any transfer-response flush or response gather;
    # clean control updates tokens from received host payloads, runs the clean transfer flush
    # gather before the batch response gather, and delivers [(101, 222)] at rank 0.
    for injected_reason in ("disk fault on col1", "", None):
        adp_mailboxes: dict[tuple[int, int, int], list] = {}
        last_stage_votes: list[list[int]] = []
        adp_execs: dict[int, PyExecutor] = {}
        adp_batches: dict[int, BatchStatePP] = {}
        rank1_gather_submissions: list[list] = []
        gather_pairs: list[tuple[list, list]] = []
        delivered_at_rank0: list[list] = []
        # Ranks: stage0 col0=0, stage0 col1=1, stage1 col0=2, stage1 col1=3
        for rank in range(4):
            pp_rank = rank // 2
            tp_rank = rank % 2
            ex = object.__new__(PyExecutor)
            ex._check_kv_cache_disk_poison = True
            ex._sync_kv_cache_disk_poison_tp = False
            ex._sync_kv_cache_disk_poison_cp = False
            ex.enable_attention_dp = True
            ex.gather_all_responses = False
            ex.max_beam_width = 1
            ex._beam_relay_stream = None
            ex.send_disk_poison_handles = [None]
            ex.send_handles = [None]
            ex.executed_batch_response_queue = Queue()
            ex.wait_on_pp_send_handles = lambda _h, _mb: None
            ex._take_capturable_guided_failures = lambda _b: []
            ex._pending_transfer_responses = []
            ex._pending_response_terminations = []
            ex._merged_transfer_flush = None
            ex._stage_responses = False
            ex._staged_responses = []
            ex._loop_iteration = 0
            ex._maybe_record_hang_diagnostic_phase = Mock()
            ex._response_channel = types.SimpleNamespace(
                route=lambda resps: list(resps),
                deliver=lambda routed, r=rank: delivered_at_rank0.append(list(routed))
                if r == 0
                else None,
            )

            def _update_tokens(sample_state, _rm=None, *, _r=rank):
                host = getattr(sample_state, "host", None)
                toks = getattr(host, "new_tokens", None)
                if toks is not None and sample_state.requests:
                    sample_state.requests[0].delivered_token = int(toks[0])

            ex.sampler = Mock(
                prepare_pp_relay=Mock(),
                update_requests=Mock(side_effect=_update_tokens),
            )
            ex._handle_nonfinite_logits = Mock()
            ex._handle_capturable_guided_decoder_errors = Mock()
            ex._handle_canceled_requests = Mock()
            ex._merge_pending_transfer_responses = Mock(return_value=False)
            ex._commit_kv_cache_stats = Mock()
            ex._remove_inflight_ids = Mock()
            ex._handle_errors = Mock()
            ex._accumulate_spec_dec_stats = Mock()
            ex._nonfinite_failing_ids = lambda _s: set()
            ex._ended_sequence_groups = lambda: False
            ex._should_emit_response = lambda _req, _ef, _fge=False: True
            ex._create_request_response = lambda req_obj, _gtc: req_obj.delivered_token
            ex.force_terminate_ctx_for_partial_reuse = False
            ex._terminate_requests = Mock()
            ex._disagg_coordinator = types.SimpleNamespace(
                reap_context_sends=Mock(),
                check_transfer_timeouts=Mock(),
                mark_response_sent=Mock(),
                fail_timed_out=Mock(),
                handle_timeouts_synced=Mock(),
            )
            ex._is_kv_manager_v2 = False
            ex.speculation_gate = None
            ex.kv_cache_transceiver = None
            ex.enable_kv_cache_events = False
            ex.enable_iter_perf_stats = False
            ex.enable_kv_cache_reuse = False
            ex.perf_manager = types.SimpleNamespace(
                enabled=False,
                compute_batch_gpu_times=Mock(),
                get_timestamp=Mock(return_value=0.0),
                record_token_time=Mock(),
                update_request_perf_metrics=Mock(),
            )
            ex.model_engine = types.SimpleNamespace(
                attn_metadata=None, kv_cache_dtype_byte_size=2.0
            )
            ex.resource_manager = Mock()
            ex.canceled_req_ids = []
            ex.inflight_req_ids = set()
            ex._disagg_pp_termination_handler = None
            ex.kv_connector_manager = None

            def _make_adp_dist(r: int, pr: int, tr: int):
                peer_next = ((pr + 1) % 2) * 2 + tr
                peer_prev = ((pr - 1) % 2) * 2 + tr
                tp_group = [0, 1] if pr == 0 else [2, 3]

                def _tp_gather(payload):
                    if r == 1:
                        rank1_gather_submissions.append(list(payload))
                        return None
                    if r == 0:
                        r1_sub = rank1_gather_submissions.pop(0)
                        gather_pairs.append((list(payload), list(r1_sub)))
                        return [list(payload), list(r1_sub)]
                    return None

                return types.SimpleNamespace(
                    rank=r,
                    pp_rank=pr,
                    tp_rank=tr,
                    pp_size=2,
                    tp_size=2,
                    cp_size=1,
                    world_size=4,
                    mapping=types.SimpleNamespace(tp_group=tp_group),
                    is_first_pp_rank=(pr == 0),
                    is_last_pp_rank=(pr == 1),
                    is_second_last_pp_rank=(pr == 0),
                    prev_pp_rank=peer_prev,
                    next_pp_rank=peer_next,
                    isend_object=lambda obj, dest, tag, src=r: (
                        adp_mailboxes.setdefault((src, dest, int(tag)), []).append(obj) or Mock()
                    ),
                    recv_object=lambda src, tag, dst=r: adp_mailboxes[(src, dst, int(tag))].pop(0),
                    tp_gather=_tp_gather,
                    tp_allgather_int64=lambda vals, prefer_cpu=False: (
                        last_stage_votes.append(list(vals))
                        or np.array(
                            [[0], [1 if injected_reason is not None else 0]],
                            dtype=np.int64,
                        )
                    ),
                )

            ex.dist = _make_adp_dist(rank, pp_rank, tp_rank)
            req = types.SimpleNamespace(
                py_request_id=100 + tp_rank,
                request_id=100 + tp_rank,
                is_attention_dp_dummy=(tp_rank == 0),
                py_kv_transfer_timed_out=False,
                is_generation_only_request=False,
                py_gen_first_emitted=False,
                is_finished=False,
                is_finished_due_to_length=False,
                is_generation_in_progress_state=True,
                is_context_init_state=False,
                state=LlmRequestState.GENERATION_IN_PROGRESS,
                streaming=True,
                py_decoding_iter=1,
                py_draft_tokens=[],
                return_perf_metrics=False,
                py_is_draft=False,
                is_disagg_context_transmission_state=False,
                is_disagg_context_complete_state=False,
                delivered_token=None,
                py_result=Mock(
                    get_diff=Mock(return_value={"col": tp_rank}),
                    reset_diff=Mock(),
                    apply_diff=Mock(),
                ),
            )
            # Rank 0 retires dummy 100; rank 1 publishes real request 101.
            ex.active_requests = [req] if pp_rank == 0 else []
            host_tokens = [111 + 111 * tp_rank] if pp_rank == 1 else None
            adp_batches[rank] = BatchStatePP(
                scheduled_requests=ScheduledRequests(),
                sample_state=SampleState(
                    requests=[req],
                    host=(
                        types.SimpleNamespace(new_tokens=host_tokens)
                        if host_tokens is not None
                        else None
                    ),
                ),
                iter_id=5,
                microbatch_id=0,
            )
            adp_execs[rank] = ex

        # Stage 1.2 settlement: stage 0 (ranks 0, 1) -> stage 1 (ranks 2, 3).
        for rank in (0, 1, 2, 3):
            monkeypatch.setattr(
                py_executor_mod,
                "poison_reason",
                lambda r=rank: injected_reason if r == 3 else None,
            )
            adp_execs[rank]._settle_pp_disk_poison(adp_batches[rank])
        assert last_stage_votes == [[0], [1 if injected_reason is not None else 0]]

        # Stage 2 return relay: stage 1 (2, 3) -> stage 0 (0, 1).
        monkeypatch.setattr(py_executor_mod, "poison_reason", lambda: None)
        sent_relay_payloads: dict[tuple[int, int], list] = {}
        for rank in (2, 3, 0, 1):
            adp_execs[rank]._ring_broadcast_sample_state(adp_batches[rank])
            if rank in (2, 3):
                for (src, dst, _tag), msgs in adp_mailboxes.items():
                    if src == rank and msgs:
                        sent_relay_payloads[(src, dst)] = list(msgs)

        # Stage 3 consumption: process rank 1 before rank 0 so rank 0 gathers
        # rank 1's actual transfer-flush and batch-response submissions.
        for rank in (2, 3, 1, 0):
            delivered = adp_execs[rank].executed_batch_response_queue.get_nowait()
            req_r = adp_batches[rank].sample_state.requests[0]
            if injected_reason is not None:
                with pytest.raises(CorruptedError):
                    adp_execs[rank]._handle_executed_batch(delivered)
                adp_execs[rank].sampler.update_requests.assert_not_called()
            else:
                adp_execs[rank]._handle_executed_batch(delivered)
                adp_execs[rank].sampler.update_requests.assert_called_once()
                upd_state = adp_execs[rank].sampler.update_requests.call_args.args[0]
                assert [r.py_request_id for r in upd_state.requests] == [100 + (rank % 2)]
                if rank in (0, 1):
                    req_r.py_result.apply_diff.assert_called_once_with({"col": rank % 2})
        assert all(not msgs for msgs in adp_mailboxes.values())
        if injected_reason is not None:
            assert gather_pairs == []
            assert rank1_gather_submissions == []
            assert delivered_at_rank0 == []
            assert (2, 0) in sent_relay_payloads and (3, 1) in sent_relay_payloads
            assert any("poison" in str(m[4]).lower() for m in sent_relay_payloads[(2, 0)])
            assert any(m[4] == injected_reason for m in sent_relay_payloads[(3, 1)])
        else:
            # Flush gather submits ([], []) first, then batch gather submits ([], [(101, 222)]).
            assert gather_pairs == [([], []), ([], [(101, 222)])]
            assert delivered_at_rank0 == [[(101, 222)]]


def test_pp1_stage_disk_sync_defers_forward_oom_and_rejects_non_draining_control(
    monkeypatch,
) -> None:
    """Verify PP1 stage-disk-sync defers ordinary forward OOM to the 2-bit vote,
    lets ADP+CP CorruptedError escape, and rejects drain=False.
    """
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CorruptedError, DiskPageFailedError

    monkeypatch.setattr(py_executor_mod, "poison_reason", lambda: None)

    for enable_adp, sync_tp, sync_cp in ((False, True, False), (True, False, True)):
        ex = object.__new__(PyExecutor)
        ex._check_kv_cache_disk_poison = True
        ex._sync_kv_cache_disk_poison_tp = sync_tp
        ex._sync_kv_cache_disk_poison_cp = sync_cp
        ex.enable_attention_dp = enable_adp
        ex.dist = types.SimpleNamespace(rank=1, pp_size=1, tp_size=2, cp_size=2 if sync_cp else 1)
        ex.kv_connector_manager = None
        ex.enable_iter_perf_stats = False
        ex.is_warmup = False
        ex._on_context_chunk_end = None
        ex._maybe_record_hang_diagnostic_phase = Mock()
        ex._handle_errors = Mock()
        ex.iter_counter = 0
        ex._iter_adp_dummy_ctx_tokens = 0
        ex._iter_adp_dummy_gen_tokens = 0
        ex.runtime_draft_len = 0
        ex.sampler = Mock(get_cache_indirection=Mock(return_value=None))
        ex._loop_on_execution_stream = True
        ex.execution_stream = None
        ex._attach_encoder_output_to_execution_stream = Mock()
        ex._compute_adp_dummy_tokens = Mock(return_value=(0, 0))
        ex.speculation_gate = None
        ex.kv_cache_manager = None
        ex._is_kv_manager_v2 = True
        ex._finish_inforward_snapshots = False
        ex.model_engine = types.SimpleNamespace(
            forward=Mock(side_effect=RuntimeError("CUDA out of memory")),
            route_capture=None,
            attn_metadata=None,
        )
        ex.resource_manager = Mock()
        ex.drafter = None
        ex.max_num_tokens = 16
        ex.enable_spec_decode = False
        ex.use_spec_decode = False
        ex._kv_connector_fail = Mock()
        ex._last_forward_step_failed = False
        ex._last_forward_step_completed_gpu_forward = False
        ex.disable_overlap_scheduler = False
        ex._forward_hot_reload = None
        ex._control_action_lock = Mock()
        ex.executor_request_queue = Mock()
        ex.control_request_barrier = Mock()
        ex.checkpoint = types.SimpleNamespace(session_id=None)

        # drain=False is rejected before lock, enqueue, or barrier on every rank.
        for rank in (0, 1):
            ex.dist.rank = rank
            with pytest.raises(RuntimeError, match="drain=False"):
                with ex.control_action(drain=False):
                    pass
            ex._control_action_lock.acquire.assert_not_called()
            ex.executor_request_queue.enqueue_control_request.assert_not_called()
            ex.control_request_barrier.wait.assert_not_called()

        # Ordinary forward OOM on PP1 + stage disk sync defers _handle_errors
        # until the 2-bit stage vote confirms whether all peers failed together
        # (symmetric error-budget recovery) or diverged (asymmetric fail-stop).
        batch = ScheduledRequests()
        assert ex._forward_step(batch) is None
        ex._handle_errors.assert_not_called()
        assert ex._deferred_forward_error_msg == "CUDA out of memory"
        assert ex._last_forward_step_failed is True
        ex._deferred_forward_error_msg = None

        # PP>1 retains direct _handle_errors fallback so inter-PP error paths stay intact.
        ex.dist.pp_size = 2
        assert ex._forward_step(batch) is None
        ex._handle_errors.assert_called_once_with("CUDA out of memory")
        ex.dist.pp_size = 1

        if enable_adp:
            # Without a CP vote, reporting the error to the client can still strand peers.
            ex._sync_kv_cache_disk_poison_cp = False
            ex.dist.cp_size = 1
            ex.dist.world_size = 2
            ex.model_engine.forward.side_effect = CorruptedError("disk read failed")
            with pytest.raises(CorruptedError, match="disk read failed"):
                ex._forward_step(batch)
            assert ex._unaligned_disk_fatal is True

    # ADP + CP _prepare_and_schedule_batch lets CorruptedError escape
    # _prefetch_for_context_requests and _schedule (never skipping TP balancing
    # into cp_allgather), while keeping DiskPageFailedError synced via CP vote.
    adp_ex = object.__new__(PyExecutor)
    adp_ex._check_kv_cache_disk_poison = True
    adp_ex._sync_kv_cache_disk_poison_tp = False
    adp_ex._sync_kv_cache_disk_poison_cp = True
    adp_ex.enable_attention_dp = True
    adp_ex._is_kv_manager_v2 = True
    adp_ex._pending_disk_error = None
    adp_ex.is_shutdown = False
    adp_ex.active_requests = [Mock()]
    adp_ex.waiting_queue = []
    adp_ex.drafter = None
    adp_ex.model_engine = None
    adp_ex._release_unused_connector_reservations = Mock()
    adp_ex._poll_encoder_steps = Mock()
    adp_ex._fetch_and_activate_new_requests = Mock(return_value=[])
    adp_ex._handle_control_request = Mock()
    adp_ex._progress_context_cancellations = Mock(side_effect=lambda r: r)
    adp_ex._cancel_waiting_disagg_requests = Mock(side_effect=lambda r: r)
    adp_ex._activate_completed_remote_tails = Mock()
    adp_ex._sweep_transfer_held_failures = Mock()
    adp_ex._finish_gen_requests_ended_by_first_token = Mock()
    adp_ex._init_iter_stats_if_sampled = Mock(return_value=None)
    adp_ex._pad_attention_dp_dummy_request = Mock()
    adp_ex._sync_stage_disk_error_before_forward = Mock()
    adp_ex._prefetch_for_context_requests = Mock(side_effect=CorruptedError("adp prefetch corrupt"))
    adp_ex._schedule = Mock()
    adp_ex._disagg_coordinator = types.SimpleNamespace(
        start_deferred_gen_receives=Mock(),
        prepare_context_schedulable=Mock(),
        poll_gen_transfers=Mock(),
        needs_post_poll_gen_cancellation=False,
        check_transfer_timeouts=Mock(),
    )
    with pytest.raises(CorruptedError, match="adp prefetch corrupt"):
        adp_ex._prepare_and_schedule_batch()
    adp_ex._sync_stage_disk_error_before_forward.assert_not_called()
    assert adp_ex._pending_disk_error is None

    adp_ex._prefetch_for_context_requests = Mock()
    adp_ex._schedule = Mock(side_effect=CorruptedError("adp schedule cleanup corrupt"))
    with pytest.raises(CorruptedError, match="adp schedule cleanup corrupt"):
        adp_ex._prepare_and_schedule_batch()
    adp_ex._sync_stage_disk_error_before_forward.assert_not_called()

    adp_ex._schedule = Mock(side_effect=DiskPageFailedError("adp page failed"))
    adp_ex._sync_stage_disk_error_before_forward = Mock(
        side_effect=DiskPageFailedError("synced page failed")
    )
    with pytest.raises(DiskPageFailedError, match="synced page failed"):
        adp_ex._prepare_and_schedule_batch()
    adp_ex._sync_stage_disk_error_before_forward.assert_called_once_with(None)
    assert isinstance(adp_ex._pending_disk_error, DiskPageFailedError)


def test_overlap_deferred_close_corrupted_error_syncs_stage_peers(
    monkeypatch,
) -> None:
    """Deferred-close CorruptedError under stage disk sync aligns all TP/CP peers without hang."""
    from concurrent.futures import ThreadPoolExecutor

    import tensorrt_llm._torch.pyexecutor.py_executor as py_executor_mod
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CorruptedError

    def _run_two_rank_case(
        *,
        stage_disk_sync: bool = True,
        with_prev: bool,
        can_queue_iter0: bool = True,
        post_forward_fail_r0: bool = False,
        site3_fail_r0: bool = False,
        site4_fail_r0: bool = False,
        site5_fail_r0: bool = False,
        sample_fail_r0: bool = False,
        ctx_fail_r0: bool = False,
        gen_fail_r0: bool = False,
        with_context_req: bool = False,
        empty_active: bool = False,
        total_iters: int = 1,
    ):
        num_ranks = 2 if stage_disk_sync else 1
        make_ex, traces = _make_stage_disk_sync_harness(
            monkeypatch,
            num_ranks,
            stage_disk_sync=stage_disk_sync,
            on_vote=lambda _r, _v, snap, tr: tr.append(f"vote:{[int(row[0]) for row in snap]}"),
            barrier_timeout=5.0,
        )
        tls = threading.local()
        published: list[int] = [0] * num_ranks
        sent_kv: list[int] = [0] * num_ranks

        monkeypatch.setattr(
            py_executor_mod,
            "poison_reason",
            lambda: getattr(tls, "poison", None),
        )

        def _run_rank(rank: int):
            tls.poison = None
            ex = make_ex(rank, defer_kv_close=True)
            ex.device_id = 0
            ex._revert_unexecuted_alloc = lambda _b: None
            ex._can_queue = lambda batch: (can_queue_iter0, can_queue_iter0)
            ex._kv_connector_start_batch = lambda batch: (can_queue_iter0, can_queue_iter0)

            def _send_kv(_reqs):
                sent_kv[rank] += 1

            ex._send_kv_async = _send_kv

            def _update_ctx(_batch):
                traces[rank].append("ctx_update")
                if ctx_fail_r0 and rank == 0:
                    tls.poison = "ctx update disk poison"
                    raise CorruptedError("ctx update disk poison")
                if tls.poison is not None:
                    raise CorruptedError(f"ctx update while poisoned: {tls.poison}")

            def _update_gen(_batch):
                traces[rank].append("gen_update")
                if gen_fail_r0 and rank == 0:
                    tls.poison = "gen update disk poison"
                    raise CorruptedError("gen update disk poison")
                if tls.poison is not None:
                    raise CorruptedError(f"gen update while poisoned: {tls.poison}")

            def _sample(batch, out):
                if sample_fail_r0 and rank == 0:
                    tls.poison = "sample disk poison"
                    raise CorruptedError("sample disk poison")
                return SampleState(requests=[])

            ex._sample_async = _sample
            ex._handle_errors = lambda *a, **kw: None
            ex._accumulate_spec_dec_stats = lambda *a, **kw: None
            ex._update_v2_context_resources = _update_ctx
            ex._update_v2_generation_resources = _update_gen
            ex._commit_kv_cache_stats = lambda *a, **kw: traces[rank].append("commit_stats")

            def _proc_prev(_cur):
                published[rank] += 1
                traces[rank].append("publish")
                if empty_active:
                    ex.active_requests = []

            ex._process_previous_batch = _proc_prev
            ex.active_requests = (
                [] if (empty_active and not with_prev) else [types.SimpleNamespace(py_request_id=1)]
            )
            ex.sampler = types.SimpleNamespace(
                update_requests=lambda state, rm: traces[rank].append("sample_update")
            )

            close_calls = [0]

            def _flush_closes():
                idx = close_calls[0]
                close_calls[0] += 1
                traces[rank].append(f"close:{idx}")
                if rank == 0:
                    if site3_fail_r0 and idx == 0:
                        tls.poison = "mid-close disk read error"
                        raise CorruptedError("mid-close disk read error")
                    if site4_fail_r0 and idx == 1:
                        tls.poison = "tail-site4 disk error"
                        raise CorruptedError("tail-site4 disk error")
                    if site5_fail_r0 and idx == 2:
                        tls.poison = "tail-site5 disk error"
                        raise CorruptedError("tail-site5 disk error")

            ex.kv_cache_manager = types.SimpleNamespace(
                enable_deferred_close=lambda *a, **kw: None,
                flush_deferred_closes=_flush_closes,
            )

            def _fwd(batch, prev_tensors):
                ex._last_forward_step_completed_gpu_forward = True
                if post_forward_fail_r0 and rank == 0:
                    tls.poison = "post-forward disk error"
                    raise CorruptedError("post-forward disk error")
                return {"logits": None}

            ex._forward_step = _fwd

            req = types.SimpleNamespace(
                py_request_id=1,
                is_dummy=False,
                py_batch_idx=0,
                is_last_context_chunk=True,
                is_disagg_context_init_state=False,
            )
            batch = ScheduledRequests()
            if with_context_req:
                batch.append_context_request(req)
            else:
                batch.append_generation_request(req)
            ex.previous_batch = (
                BatchState(
                    scheduled_requests=batch,
                    sample_state=SampleState(device=None, requests=[req]),
                    gpu_forward_events_from_perf_pool=False,
                )
                if with_prev
                else None
            )
            ex.has_previous_draft_tokens = False

            sched_calls = [0]

            def _prep(*a, **kw):
                call = sched_calls[0]
                sched_calls[0] += 1
                if call < total_iters:
                    return batch, None
                return None, None

            ex._prepare_and_schedule_batch = _prep

            try:
                ex._executor_loop_overlap()
                return None
            except BaseException as exc:  # noqa: BLE001
                return exc

        with ThreadPoolExecutor(max_workers=num_ranks) as pool:
            futs = [pool.submit(_run_rank, r) for r in range(num_ranks)]
            results = [f.result(timeout=5.0) for f in futs]
        return results, traces, published, sent_kv

    # 1. Healthy control: flush_deferred_closes keeps its original pre-commit timing,
    #    and stays enabled on subsequent iterations after an idle tail drain.
    res, traces, published, _ = _run_two_rank_case(with_prev=True)
    assert res == [None, None]
    assert published == [1, 1]
    for r in (0, 1):
        assert traces[r][:7] == [
            "close:0",
            "sample_update",
            "vote:[0, 0]",
            "commit_stats",
            "gen_update",
            "vote:[0, 0]",
            "publish",
        ]
    res, traces, published, _ = _run_two_rank_case(
        with_prev=True, can_queue_iter0=False, empty_active=True, total_iters=2
    )
    assert res == [None, None]
    for r in (0, 1):
        assert sum(1 for ev in traces[r] if ev.startswith("close:")) >= 4

    # 2. Default single-rank path (stage_disk_sync=False): re-raises immediately.
    res, traces, published, _ = _run_two_rank_case(
        stage_disk_sync=False, with_prev=True, site3_fail_r0=True
    )
    assert isinstance(res[0], CorruptedError)
    assert published == [0]
    assert traces[0] == ["close:0"]

    # 3. Steady-state previous_batch (both can_queue=True and drain can_queue=False):
    #    rank 0 mid-close CorruptedError pairs rank 1's vote; both raise before publishing.
    #    On drain (can_queue=False), rollback also runs a paired stage vote (I3-B2).
    for can_queue in (True, False):
        res, traces, published, sent_kv = _run_two_rank_case(
            with_prev=True, can_queue_iter0=can_queue, site3_fail_r0=True
        )
        assert all(isinstance(exc, CorruptedError) for exc in res)
        assert published == [0, 0]
        assert sent_kv == [0, 0]
        prefix = [] if can_queue else ["vote:[0, 0]"]
        assert traces[0] == prefix + ["close:0", "vote:[1, 0]"]
        assert traces[1] == prefix + ["close:0", "sample_update", "vote:[1, 0]"]

    # 4. Post-GPU-forward CorruptedError (aborted_previous_batch=True) + close also fails:
    #    exactly one paired stage vote; both ranks raise before publishing.
    res, traces, published, sent_kv = _run_two_rank_case(
        with_prev=True, post_forward_fail_r0=True, site3_fail_r0=True
    )
    assert all(isinstance(exc, CorruptedError) for exc in res)
    assert published == [0, 0]
    assert sent_kv == [0, 0]
    assert traces[0] == ["close:0", "vote:[1, 0]"]
    assert traces[1] == ["close:0", "sample_update", "vote:[1, 0]"]

    # 5. First batch after idle (previous_batch=None, context request): initial vote passes,
    #    rank 0 catches mid-close error as pending, skips poisoned V2 ctx update, and both
    #    ranks meet at the same-iteration pre-publish stage sync and raise.
    res, traces, published, _ = _run_two_rank_case(
        with_prev=False, site3_fail_r0=True, with_context_req=True
    )
    assert all(isinstance(exc, CorruptedError) for exc in res)
    assert published == [0, 0]
    assert traces[0] == ["vote:[0, 0]", "close:0", "vote:[1, 0]"]
    assert traces[1] == ["vote:[0, 0]", "close:0", "ctx_update", "vote:[1, 0]"]

    # 6. Tail idle flushes (Site 4 and Site 5 when active_requests becomes empty):
    #    synchronized by production end-of-iteration stage sync before any next fetch/shutdown.
    for site4, site5 in ((True, False), (False, True)):
        res, traces, published, _ = _run_two_rank_case(
            with_prev=True,
            can_queue_iter0=False,
            empty_active=True,
            site4_fail_r0=site4,
            site5_fail_r0=site5,
        )
        assert all(isinstance(exc, CorruptedError) for exc in res)
        assert published == [1, 1]
        assert traces[0][-1] == "vote:[1, 0]"
        assert traces[1][-1] == "vote:[1, 0]"

    # 7. Overlap single-rank CorruptedError in batch-N sample (I3-B4), batch-N CTX update (I3-B1),
    #    or batch-(N-1) GEN update (I3-B1 / 11395): poisoned rank stops touching KVCM2 and both
    #    ranks abort synchronously BEFORE _handle_responses (published == [0, 0]).
    for fail_kw, forbid_r0 in (
        (
            {"sample_fail_r0": True, "with_context_req": True},
            {"ctx_update", "commit_stats", "gen_update"},
        ),
        ({"ctx_fail_r0": True, "with_context_req": True}, {"commit_stats", "gen_update"}),
        ({"gen_fail_r0": True}, set()),
    ):
        res, traces, published, _ = _run_two_rank_case(with_prev=True, **fail_kw)
        assert all(isinstance(exc, CorruptedError) for exc in res)
        assert published == [0, 0]
        assert not (forbid_r0 & set(traces[0]))
        assert traces[0][-1] == "vote:[1, 0]"
        assert traces[1][-1] == "vote:[1, 0]"


def test_stage_disk_sync_rollback_2bit_precedence_and_unaligned_fatal(
    monkeypatch,
) -> None:
    """Verify ordinary rollback sync, after-sample 2-bit disk-poison precedence over forward error,
    and post-publish _unaligned_disk_fatal arming across normal, non-ADP, and ADP merged flushes.
    """
    from concurrent.futures import ThreadPoolExecutor

    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CorruptedError

    monkeypatch.setattr(py_executor_mod, "poison_reason", lambda: None)

    # 1. Ordinary rollback sync (I3-B2): TP4 readiness diverges, extra_reserved=0,
    #    rank 0 hits CorruptedError in _revert_unexecuted_alloc -> all 4 ranks raise CorruptedError.
    ag4 = _make_barrier_allgather(4)

    def _run_tp4_rollback(r: int):
        ex = object.__new__(PyExecutor)
        ex._check_kv_cache_disk_poison = True
        ex._sync_kv_cache_disk_poison_tp = True
        ex._sync_kv_cache_disk_poison_cp = False
        ex._pending_disk_error = None
        ex.dist = types.SimpleNamespace(tp_allgather_int64=ag4(r))
        ex._revert_unexecuted_alloc = Mock(
            side_effect=CorruptedError("rollback disk poison") if r == 0 else None
        )
        try:
            ex._revert_unexecuted_alloc_synced(ScheduledRequests())
            return None
        except BaseException as exc:  # noqa: BLE001
            return exc

    with ThreadPoolExecutor(max_workers=4) as pool:
        rb_res = list(pool.map(_run_tp4_rollback, range(4)))
    assert all(isinstance(exc, CorruptedError) for exc in rb_res)

    # 2. 2-bit precedence in _check_kv_cache_disk_poison_after_sample:
    #    when rank 0 votes ordinary forward failure (bit 2) and rank 1 votes disk poison (bit 1),
    #    disk poison wins on BOTH ranks (returns poison reason rather than raising RuntimeError).
    #    (Symmetric [2,2] recovery and asymmetric [2,0] RuntimeError abort are covered end-to-end
    #    across all 3 loop modes in test_stage_disk_sync_forward_error_recovery_and_asymmetric_abort.)
    ag2 = _make_barrier_allgather(2)

    def _run_2bit_precedence(r: int):
        ex = object.__new__(PyExecutor)
        ex._check_kv_cache_disk_poison = True
        ex._sync_kv_cache_disk_poison_tp = True
        ex._sync_kv_cache_disk_poison_cp = False
        ex.dist = types.SimpleNamespace(tp_allgather_int64=ag2(r))
        return ex._check_kv_cache_disk_poison_after_sample(
            local_forward_failed=(r == 0),
            local_poison_override="rank 1 disk poison" if r == 1 else None,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        out = list(pool.map(_run_2bit_precedence, range(2)))
    assert isinstance(out[0], str) and "peer rank(s) [1]" in out[0]
    assert out[1] == "rank 1 disk poison"

    # 3. Post-publish termination CorruptedError sets _unaligned_disk_fatal on
    #    world_size > 1 (I3-B6/B7) and preserves False on single-rank across
    #    normal publish, non-ADP _handle_nonfinite_logits -> _handle_errors,
    #    and ADP merged transfer flush in _enqueue_responses.
    for world_size, expect_flag in ((2, True), (1, False)):
        ex_u = object.__new__(PyExecutor)
        ex_u.dist = types.SimpleNamespace(world_size=world_size)
        ex_u._unaligned_disk_fatal = False
        ex_u._pending_disk_error = None
        ex_u._enqueue_responses = Mock()
        ex_u._terminate_requests = Mock(side_effect=CorruptedError("post-response poison"))
        with pytest.raises(CorruptedError, match="post-response poison"):
            ex_u._publish_responses_and_terminate([(1, Mock())], [Mock()])
        ex_u._enqueue_responses.assert_called_once()
        assert ex_u._unaligned_disk_fatal is expect_flag

    for mode, world_size, expect_flag in (
        ("nonfinite_non_adp", 2, True),
        ("nonfinite_non_adp", 1, False),
        ("nonfinite_adp_merged", 2, True),
    ):
        err_post = CorruptedError(f"post-publish discard failed ({mode})")
        pending_req = types.SimpleNamespace(
            py_request_id=6,
            py_client_id=12,
            is_child=False,
            parent_request_id=None,
            is_finished=True,
            is_generation_only_request=False,
            py_request_terminated=False,
            py_request_resources_released=False,
        )
        failed_req = types.SimpleNamespace(
            py_request_id=7,
            py_client_id=14,
            is_child=False,
            parent_request_id=None,
            is_finished=True,
            is_generation_only_request=False,
            py_request_terminated=False,
            py_request_resources_released=False,
        )
        ex_p = object.__new__(PyExecutor)
        ex_p._merged_transfer_flush = None
        ex_p._pending_disk_error = None
        ex_p._unaligned_disk_fatal = False
        ex_p._check_kv_cache_disk_poison = True
        ex_p._sync_kv_cache_disk_poison_tp = mode == "nonfinite_non_adp" and world_size > 1
        ex_p._sync_kv_cache_disk_poison_cp = False
        ex_p.enable_attention_dp = mode == "nonfinite_adp_merged"
        ex_p.gather_all_responses = False
        ex_p.dist = types.SimpleNamespace(
            rank=0, world_size=world_size, tp_size=world_size, cp_size=1, pp_size=1
        )
        ex_p.active_requests = [failed_req]
        ex_p._fatal_error = None
        ex_p._pending_transfer_responses = [(6, Mock())] if mode == "nonfinite_non_adp" else []
        ex_p._pending_response_terminations = [pending_req] if mode == "nonfinite_non_adp" else []
        ex_p._prefetched_request_ids = set()
        ex_p.model_engine = None
        ex_p.draft_model_engine = None
        ex_p._release_multimodal_resources = Mock()
        ex_p._response_channel = Mock()
        ex_p._wait_for_model_engine_input_copy = Mock()
        ex_p._nonfinite_failing_ids = lambda _: {7}
        ex_p._transfer_owns_request_blocks = lambda _: False
        ex_p._held_transfer_failures = lambda: {}
        ex_p._can_release_request = lambda _: True
        ex_p._disagg_coordinator = types.SimpleNamespace(
            defer_gen_termination=lambda _: False,
            forget_request=lambda _: None,
        )
        ex_p._disagg_pp_termination_handler = None
        ex_p.sampler = Mock()
        events_p: list[tuple[str, object]] = []
        ex_p._gather_and_publish_responses = lambda rows, ev=events_p: ev.append(
            ("published", [rid for rid, _ in rows])
        )

        def _free_post(req, ev=events_p, err=err_post):
            ev.append(("free", req.py_request_id))
            if req.py_request_id == 7:
                raise err

        ex_p.resource_manager = types.SimpleNamespace(free_resources=_free_post)
        with pytest.raises(CorruptedError) as exc_info:
            ex_p._handle_nonfinite_logits(types.SimpleNamespace(requests=[failed_req]))
            if mode == "nonfinite_adp_merged":
                assert ex_p._merge_pending_transfer_responses()
                ex_p._enqueue_responses([])
        assert exc_info.value is err_post
        assert ex_p._unaligned_disk_fatal is expect_flag
        if mode == "nonfinite_non_adp":
            assert events_p == [("published", [6, 7]), ("free", 6), ("free", 7)]
        else:
            assert events_p == [("published", [7]), ("free", 7)]

    # When a stage disk error is already pending, post-publish termination defers
    # without raising early or marking _unaligned_disk_fatal.
    ex_def = object.__new__(PyExecutor)
    ex_def._merged_transfer_flush = ([(9, Mock())], [Mock()])
    ex_def._check_kv_cache_disk_poison = True
    ex_def._sync_kv_cache_disk_poison_tp = True
    ex_def._sync_kv_cache_disk_poison_cp = False
    ex_def._pending_disk_error = CorruptedError("already pending")
    ex_def._unaligned_disk_fatal = False
    ex_def._gather_and_publish_responses = Mock()
    ex_def._terminate_requests_deferring_disk_poison = Mock()
    ex_def._terminate_request = Mock()
    ex_def._enqueue_responses([])
    ex_def._gather_and_publish_responses.assert_called_once()
    ex_def._terminate_requests_deferring_disk_poison.assert_called_once()
    ex_def._terminate_request.assert_not_called()
    assert ex_def._unaligned_disk_fatal is False


def test_non_overlap_stage_disk_sync_defers_sampler_poison_to_post_update_vote(
    monkeypatch,
) -> None:
    """Non-overlap _executor_loop routes sampler and V2-gen disk poison to the post-update sync."""
    from concurrent.futures import ThreadPoolExecutor

    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CorruptedError

    for fault_mode in ("corrupted", "cuda_with_poison", "v2_gen"):
        make_ex, events_no = _make_stage_disk_sync_harness(
            monkeypatch,
            2,
            on_vote=lambda _r, vals, _snap, tr: tr.append(f"allgather:{vals[0]}"),
        )
        poison_by_tid: dict[int, str | None] = {}
        monkeypatch.setattr(
            py_executor_mod,
            "poison_reason",
            lambda tbl=poison_by_tid: tbl.get(threading.get_ident()),
        )

        def _run_nonoverlap(rank: int, mode: str = fault_mode):
            poison_by_tid[threading.get_ident()] = (
                "disk io failed on rank 1" if (mode == "cuda_with_poison" and rank == 1) else None
            )
            ex = make_ex(rank)
            ex._is_warmup = True
            batch = types.SimpleNamespace(
                encoder_requests=[], paused_requests=[], all_requests=lambda: []
            )
            step_count = [0]

            def _bounded_prepare():
                step_count[0] += 1
                return (None, None) if step_count[0] > 1 else (batch, None)

            ex._prepare_and_schedule_batch = _bounded_prepare
            ex._sample_async = lambda _b, _o: types.SimpleNamespace(requests=[])

            def _sampler_update(_ss, _rm):
                events_no[rank].append("sampler_update")
                if rank == 1:
                    if mode == "corrupted":
                        raise CorruptedError("sampler disk poison on rank 1")
                    if mode == "cuda_with_poison":
                        raise RuntimeError("CUDA error from disk poison on rank 1")

            ex.sampler = types.SimpleNamespace(update_requests=_sampler_update)
            ex._handle_errors = Mock(
                side_effect=lambda _msg: events_no[rank].append("handle_errors")
            )
            ex._nonfinite_failing_ids = lambda _ss: set()
            ex._accumulate_spec_dec_stats = lambda _ss: None
            ex._update_v2_context_resources = lambda _b: events_no[rank].append("v2_ctx")

            def _update_v2_gen(_b):
                if mode == "v2_gen" and rank == 1:
                    raise CorruptedError("v2 gen poison on rank 1")
                events_no[rank].append("v2_gen")

            ex._update_v2_generation_resources = _update_v2_gen
            ex._send_kv_async = lambda _r: events_no[rank].append("send_kv")
            ex._merge_pending_transfer_responses = lambda: False
            ex._handle_responses = lambda: (events_no[rank].append("handle_responses"), [])[1]

            try:
                ex._executor_loop()
                return None
            except BaseException as exc:  # noqa: BLE001
                return exc

        with ThreadPoolExecutor(max_workers=2) as pool:
            no_res = list(pool.map(_run_nonoverlap, range(2)))
        assert all(isinstance(exc, CorruptedError) for exc in no_res), (fault_mode, no_res)
        assert "handle_errors" not in events_no[1]
        assert "send_kv" not in events_no[0] and "handle_responses" not in events_no[0]
        if fault_mode in ("corrupted", "cuda_with_poison"):
            assert "v2_ctx" not in events_no[1] and "v2_gen" not in events_no[1]
            assert events_no[1] == ["sampler_update", "allgather:1"]
        else:
            assert events_no[1] == ["sampler_update", "v2_ctx", "allgather:1"]


def test_pp_two_stage_finalizer_and_rebalance_disk_poison_arm_unaligned_fatal(
    monkeypatch,
) -> None:
    """PP two-stage V2 resource finalization and rebalance poison arm unaligned fatal exit."""
    from tensorrt_llm._torch.pyexecutor import py_executor as py_exec_mod
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CorruptedError, DiskPageFailedError

    # 1. PP two-stage finalizer fault injection through real V2 update_context_resources
    #    -> _resize_context_history -> cache.resize() as well as generation resource updates.
    #    Includes publisher-local failure on rank 0 and other-stage failures on rank 1
    #    after rank 0 has already delivered its batch response.
    def _make_pp_finalizer_exec(rank: int, *, delivered_sink: list | None = None):
        req = types.SimpleNamespace(
            py_request_id=33,
            context_remaining_length=0,
            context_current_position=128,
        )
        page = types.SimpleNamespace(is_active=True, resize=Mock(return_value=True))
        mgr = object.__new__(KVCacheManagerV2)
        mgr.kv_cache_map = {33: page}
        mgr._settle_alignment_forfeit = Mock()
        mgr.kv_cache_type = 1
        mgr.enable_block_reuse = False
        mgr.block_reuse_policy = None
        mgr._commit_branch_snapshots = False
        mgr.try_commit_blocks = Mock()
        mgr.conversation_manager = None
        mgr.update_resources = Mock()

        ex = object.__new__(PyExecutor)
        ex._check_kv_cache_disk_poison = True
        ex._is_kv_manager_v2 = True
        ex.enable_joint_kv_cache_reuse = False
        ex.kv_cache_manager = mgr
        ex._unaligned_disk_fatal = False
        ex.dist = types.SimpleNamespace(
            tp_size=1, cp_size=1, pp_size=2, world_size=2, rank=rank, pp_rank=rank
        )
        ex.max_beam_width = 1
        ex.enable_attention_dp = False
        ex.enable_iter_perf_stats = False
        ex.speculation_gate = None
        ex.kv_cache_transceiver = object()
        ex._disagg_pp_termination_handler = None
        ex._disagg_coordinator = types.SimpleNamespace(
            reap_context_sends=Mock(),
            check_transfer_timeouts=Mock(),
            handle_timeouts_synced=Mock(),
        )
        ex.resource_manager = Mock()
        ex.resource_manager.get_resource_manager.return_value = None
        ex.model_engine = Mock()
        ex._update_requests = Mock()
        ex._handle_guided_decoder_errors = Mock()
        ex._send_kv_async = Mock()
        ex._flush_pending_transfer_responses = Mock()
        ex._handle_nonfinite_logits = Mock()
        ex._merge_pending_transfer_responses = Mock()
        ex._handle_canceled_requests = Mock()
        ex._remove_inflight_ids = Mock()
        ex._commit_kv_cache_stats = Mock()
        ex._flush_iter_stats_synced = Mock()
        if delivered_sink is not None:
            ex._handle_responses = Mock(
                side_effect=lambda **_kw: (delivered_sink.append((33, "ok")), [])[1]
            )
        else:
            ex._handle_responses = Mock(return_value=[])
        ex._update_v2_generation_resources = Mock()
        sched = types.SimpleNamespace(
            context_requests=[req],
            context_requests_last_chunk=[req],
            added_inflight_req_ids=[],
        )
        exec_batch = types.SimpleNamespace(
            disk_poison_error=None,
            relay_error=None,
            scheduled_requests=sched,
            sample_state=types.SimpleNamespace(requests=[], sampler_event=None),
            guided_decoder_failures=[],
        )
        return ex, page, exec_batch

    for stage_kind, exc_to_raise, poison_msg in (
        ("publish_stage_ctx", CorruptedError("pp ctx fatal"), None),
        ("other_stage_ctx_failed_page", DiskPageFailedError(), None),
        ("other_stage_gen_cuda_poison", RuntimeError("cuda fault"), "disk poisoned"),
    ):
        cur_poison: list[str | None] = [None]
        monkeypatch.setattr(py_exec_mod, "poison_reason", lambda: cur_poison[0])
        if stage_kind == "publish_stage_ctx":
            ex0, page0, batch0 = _make_pp_finalizer_exec(0)
            page0.resize.side_effect = exc_to_raise
            with pytest.raises(type(exc_to_raise)):
                ex0._handle_executed_batch(batch0)
            assert ex0._unaligned_disk_fatal is True
            ex0._send_kv_async.assert_not_called()
            ex0._handle_responses.assert_not_called()
            page0.resize.assert_called_once_with(None, 128, complete_optional_recovery=True)
        else:
            delivered: list[tuple[int, str]] = []
            ex0, page0, batch0 = _make_pp_finalizer_exec(0, delivered_sink=delivered)
            ex0._handle_executed_batch(batch0)
            assert delivered == [(33, "ok")]
            assert ex0._unaligned_disk_fatal is False
            page0.resize.assert_called_once_with(None, 128, complete_optional_recovery=True)

            ex1, page1, batch1 = _make_pp_finalizer_exec(1)
            if stage_kind == "other_stage_ctx_failed_page":
                page1.resize.side_effect = exc_to_raise
            else:
                # Poison stays clear through context resize and latches only when generation raises.
                def _fail_gen(_batch, _exc=exc_to_raise, _msg=poison_msg):
                    cur_poison[0] = _msg
                    raise _exc

                ex1._update_v2_generation_resources = Mock(side_effect=_fail_gen)
            with pytest.raises(type(exc_to_raise)):
                ex1._handle_executed_batch(batch1)
            assert delivered == [(33, "ok")]
            assert ex0._unaligned_disk_fatal is False
            assert ex1._unaligned_disk_fatal is True
            ex1._send_kv_async.assert_not_called()
            ex1._handle_responses.assert_not_called()
            page1.resize.assert_called_once_with(None, 128, complete_optional_recovery=True)

    # 2. Online KV pool rebalance poison check (I4-B4): poison latched during adjust() raises
    #    CorruptedError, arms _unaligned_disk_fatal, and never calls resume_request.
    poison_state: list[str | None] = [None]
    monkeypatch.setattr(py_exec_mod, "poison_reason", lambda: poison_state[0])
    ex_rb = object.__new__(PyExecutor)
    ex_rb._defer_generation_only_release = False
    ex_rb._enable_remote_tail_adp = False
    ex_rb._unaligned_disk_fatal = False
    ex_rb.dist = types.SimpleNamespace(world_size=2)
    req_rb = types.SimpleNamespace(py_request_id=7)
    ex_rb.active_requests = [req_rb]
    resumed = []
    ex_rb._suspend_padding_dummies_for_rebalance = lambda _m: []
    ex_rb._resume_padding_dummies_after_rebalance = lambda _m, _d: None

    def _poison_adjust():
        poison_state[0] = "rebalance shrink corrupted"

    ex_rb.kv_cache_manager = types.SimpleNamespace(
        is_request_active=lambda _rid: True,
        suspend_request=lambda _r: None,
        resume_request=lambda r: resumed.append(r),
        impl=types.SimpleNamespace(adjust=_poison_adjust),
    )
    with pytest.raises(CorruptedError, match="rebalance shrink corrupted"):
        ex_rb._rebalance_kv_pools_now()
    assert ex_rb._unaligned_disk_fatal is True
    assert resumed == []


def test_multistep_decode_disk_sync_offset_vote(monkeypatch) -> None:
    """Multistep decode keeps 4-col wire format diskless and rejects offset divergence with disk."""
    from concurrent.futures import ThreadPoolExecutor

    from tensorrt_llm._torch.pyexecutor import multistep_decode as md_mod

    monkeypatch.setattr(md_mod, "poison_reason", lambda: None)
    monkeypatch.setattr(md_mod.MultistepDecode, "reserve", classmethod(lambda cls, _ex, _batch: 3))
    monkeypatch.setattr(
        md_mod.MultistepDecode, "release", classmethod(lambda cls, _ex, _req, _n: None)
    )
    for disk_sync in (False, True):
        seen_rows: list[list[int]] = [[], []]
        ag2 = _make_barrier_allgather(
            2, on_vote=lambda rank, vals, _snap: seen_rows.__setitem__(rank, vals)
        )

        def _run_ms(rank: int, sync: bool = disk_sync):
            ms = md_mod.MultistepDecode()
            ms.retry_pending = True
            req = types.SimpleNamespace(
                py_request_id=42,
                context_chunk_size=16,
                context_current_position=0 if rank == 0 else 64,
            )
            batch = types.SimpleNamespace(
                context_requests=[req],
                generation_requests=[],
                all_requests=lambda: [req],
            )
            ex_ms = types.SimpleNamespace(
                _has_stage_disk_poison_sync=sync,
                previous_batch=None,
                dist=types.SimpleNamespace(
                    tp_size=2,
                    tp_allgather_int64=ag2(rank),
                ),
            )
            return ms.admit(ex_ms, batch, can_queue=True)

        with ThreadPoolExecutor(max_workers=2) as pool:
            ms_res = list(pool.map(_run_ms, range(2)))
        if not disk_sync:
            assert len(seen_rows[0]) == 4 and len(seen_rows[1]) == 4
            assert all(aligned and reserved == 3 for aligned, reserved in ms_res)
        else:
            assert len(seen_rows[0]) == 5 and seen_rows[0][3] == 0 and seen_rows[1][3] == 64
            assert all(not aligned and reserved == 0 for aligned, reserved in ms_res)


def test_multistep_decode_disk_sync_startup_hook_check(monkeypatch) -> None:
    """ModelEngine startup hook check synchronizes multistep-graph env errors and disk mismatch."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tensorrt_llm._torch.pyexecutor import model_engine as me_mod
    from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

    tls = threading.local()
    real_os = me_mod.os

    class _ThreadLocalEnv:
        def get(self, key, default=""):
            if key == "TRTLLM_DSPARK_MULTISTEP_GRAPH":
                return getattr(tls, "raw", "")
            return real_os.environ.get(key, default)

    monkeypatch.setattr(me_mod, "os", types.SimpleNamespace(environ=_ThreadLocalEnv()))

    def _run_case(raw_vals, disk_sizes, has_hook=True):
        ag2 = _make_barrier_allgather(len(raw_vals))
        votes = [[] for _ in raw_vals]

        def _worker(rank: int):
            raw = raw_vals[rank]
            tls.raw = raw

            class _Model:
                @property
                def runtime_hooks(self):
                    if not has_hook:
                        return RuntimeHooks()
                    if raw == "bad":
                        raise ValueError("TRTLLM_DSPARK_MULTISTEP_GRAPH invalid")
                    val = raw == "1" if raw in ("0", "1") else False
                    return RuntimeHooks(multistep_decode_graph=val)

            mp = types.SimpleNamespace(
                world_size=len(raw_vals),
                tp_size=len(raw_vals),
                pp_size=1,
                cp_size=1,
                rank=rank,
                enable_attention_dp=False,
            )

            def _gather(vals, prefer_cpu=False):
                votes[rank].append(list(vals))
                return ag2(rank)(vals, prefer_cpu=prefer_cpu)

            eng = object.__new__(ModelEngine)
            eng.mapping = mp
            eng.dist = types.SimpleNamespace(
                mapping=mp,
                world_size=len(raw_vals),
                tp_size=len(raw_vals),
                rank=rank,
                tp_allgather_int64=_gather,
            )
            eng.model = _Model()
            eng.spec_config = (
                types.SimpleNamespace(
                    spec_dec_mode=types.SimpleNamespace(is_dspark=lambda: True),
                    draft_is_embedded_in_target=True,
                )
                if has_hook
                else None
            )
            eng.llm_args = types.SimpleNamespace(
                kv_cache_config=types.SimpleNamespace(
                    use_kv_cache_manager_v2=True,
                    disk_cache_size=disk_sizes[rank],
                )
            )
            try:
                return eng._resolve_runtime_hooks_with_multistep_disk_check().multistep_decode_graph
            except ValueError as err:
                return err

        with ThreadPoolExecutor(max_workers=len(raw_vals)) as pool:
            return list(pool.map(_worker, range(len(raw_vals)))), votes

    for raw_vals, disk_sizes in (
        (("0", "1"), (1, 1)),
        (("bad", "0"), (1, 1)),
        (("1", "0"), (0, 1)),
        (("0", "bad"), (0, 0)),
    ):
        res, _ = _run_case(raw_vals, disk_sizes, has_hook=True)
        assert all(isinstance(v, ValueError) for v in res), res

    res_diskless, _ = _run_case(("0", "1"), (0, 0), has_hook=True)
    assert res_diskless == [False, True]

    res_non_target, votes_non_target = _run_case(("bad", "1"), (1, 1), has_hook=False)
    assert res_non_target == [None, None]
    assert not any(votes_non_target)


@pytest.mark.parametrize("loop_mode", ["non_overlap", "overlap_idle", "overlap_prev"])
@pytest.mark.parametrize("scenario", ["symmetric_recover", "asymmetric_abort"])
def test_stage_disk_sync_forward_error_recovery_and_asymmetric_abort(
    monkeypatch, loop_mode: str, scenario: str
) -> None:
    """I2: symmetric ordinary forward failures recover after the 2-bit vote; asymmetric ones abort cleanly."""
    from concurrent.futures import ThreadPoolExecutor

    make_ex, traces = _make_stage_disk_sync_harness(monkeypatch, 2)
    completed_batches = [0, 0]
    staged_flushed = [0, 0]
    handle_err_calls = [0, 0]

    def _run_rank(rank: int):
        ex = make_ex(rank)
        ex._staged_responses = [("resp_prev",)] if rank == 0 else []
        ex._stage_responses_enabled = True

        def _upd(_ss, _rm=None, *, defer_disk_poison_check=False):
            if not defer_disk_poison_check:
                ex._check_kv_cache_disk_poison_after_sample()
            traces[rank].append("update_requests")

        ex._update_requests = _upd
        ex._commit_overlap_samples = lambda prev_b: (
            ex._update_requests(prev_b.sample_state),
            traces[rank].append("commit_overlap"),
        )
        ex._process_previous_batch = lambda _sb: (
            traces[rank].append("process_prev"),
            completed_batches.__setitem__(rank, completed_batches[rank] + 1),
        )
        ex._handle_responses = lambda: (
            completed_batches.__setitem__(rank, completed_batches[rank] + 1),
            [],
        )[1]
        ex._flush_staged_responses = lambda: (
            staged_flushed.__setitem__(rank, staged_flushed[rank] + len(ex._staged_responses)),
            ex._staged_responses.clear(),
        )
        ex._handle_errors = lambda msg: (
            handle_err_calls.__setitem__(rank, handle_err_calls[rank] + 1),
            traces[rank].append(f"handle_errors:{msg}"),
        )
        batch = types.SimpleNamespace(
            encoder_requests=[],
            context_requests=[],
            generation_requests=[],
            paused_requests=[],
            all_requests=lambda: [],
        )
        if loop_mode == "overlap_prev":
            ex.previous_batch = BatchState(
                scheduled_requests=batch,
                sample_state=SampleState(requests=[]),
            )
        step = [0]

        def _prep(defer_gen_receives=False):
            step[0] += 1
            limit = 2 if loop_mode == "non_overlap" else 3
            return (None, None) if step[0] > limit else (batch, None)

        def _fwd(_b, *_args, **_kw):
            if step[0] == 1 and (scenario == "symmetric_recover" or rank == 1):
                ex._last_forward_step_failed = True
                ex._deferred_forward_error_msg = "ordinary OOM"
                return None
            ex._last_forward_step_failed = False
            return {"logits": None}

        ex._prepare_and_schedule_batch = _prep
        ex._forward_step = _fwd
        try:
            if loop_mode == "non_overlap":
                ex._executor_loop()
            else:
                ex._executor_loop_overlap()
            return None
        except BaseException as exc:  # noqa: BLE001
            return exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        res = list(pool.map(_run_rank, range(2)))
    if scenario == "symmetric_recover":
        assert res == [None, None], (loop_mode, res)
        assert handle_err_calls == [1, 1], (loop_mode, handle_err_calls)
        assert all(c >= 1 for c in completed_batches), (loop_mode, completed_batches)
        if loop_mode != "non_overlap":
            assert staged_flushed[0] == 1, (loop_mode, staged_flushed)
    else:
        assert all(isinstance(exc, RuntimeError) for exc in res), (loop_mode, res)
        assert not any(isinstance(exc, threading.BrokenBarrierError) for exc in res), (
            loop_mode,
            res,
        )
        assert handle_err_calls == [0, 0], (loop_mode, handle_err_calls)
        assert staged_flushed == [0, 0], (loop_mode, staged_flushed)


@pytest.mark.parametrize(
    "case",
    ["local_close_poison", "peer_close_poison", "unilateral_fwd_fail", "normal_exit"],
)
def test_stage_disk_sync_staged_responses_gated_on_deferred_close_poison(
    monkeypatch, case: str
) -> None:
    """IO-C: real _event_loop_wrapper + _executor_loop_cleanup + ResponseChannel
    never leaks unverified staged responses.
    """
    from concurrent.futures import ThreadPoolExecutor

    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CorruptedError

    monkeypatch.setattr(
        py_executor_mod,
        "start_rank_crash_kill_watchdog",
        lambda *_a, **_kw: types.SimpleNamespace(cancel=lambda: None, deadline=None),
        raising=False,
    )
    monkeypatch.setattr(
        py_executor_mod, "hard_kill_on_rank_crash", lambda *_a, **_kw: None, raising=False
    )
    monkeypatch.setattr(
        py_executor_mod.monitor_triggers, "notify_error", lambda *_a, **_kw: None, raising=False
    )

    make_ex, _ = _make_stage_disk_sync_harness(monkeypatch, 2)
    channels = [ResponseChannel(), ResponseChannel()]
    sentinel_resp = object()
    executors: list[PyExecutor | None] = [None, None]

    def _run_rank(rank: int):
        ex = make_ex(rank, defer_kv_close=True)
        executors[rank] = ex
        ex._response_channel = channels[rank]
        # Bind real _flush_staged_responses instead of the harness no-op so ResponseChannel is exercised.
        del ex._flush_staged_responses
        ex._staged_responses = [(19, sentinel_resp, None)] if rank == 0 else []
        ex._staged_retirements = [19] if rank == 0 else []
        ex._stage_responses_enabled = True
        ex.shutdown_event = threading.Event()
        ex._event_loop_error = None
        ex._fatal_error = None
        ex._event_loop_error_delivered = threading.Event()
        ex.enable_batch_waiting = False
        ex.garbage_collection_gen0_threshold = None
        ex.num_micro_batches = 0
        ex._apply_dynamo_recompile_limit = lambda: None
        ex._release_memory_monitor = lambda: None
        ex._close_forward_hot_reload = lambda: None
        fail_close = (case == "local_close_poison" and rank == 0) or (
            case == "peer_close_poison" and rank == 1
        )
        ex.kv_cache_manager = types.SimpleNamespace(
            enable_deferred_close=lambda *a, **kw: None,
            flush_deferred_closes=(
                (lambda: (_ for _ in ()).throw(CorruptedError("close disk fail")))
                if fail_close
                else (lambda: None)
            ),
        )
        ex._process_previous_batch = lambda _sb: None
        batch = types.SimpleNamespace(
            encoder_requests=[],
            context_requests=[],
            generation_requests=[],
            paused_requests=[],
            all_requests=lambda: [],
        )
        ex.previous_batch = BatchState(
            scheduled_requests=batch,
            sample_state=SampleState(requests=[]),
        )
        if case == "unilateral_fwd_fail" and rank == 1:
            ex._forward_step = lambda _b, *_a, **_kw: (
                setattr(ex, "_last_forward_step_failed", True),
                setattr(ex, "_deferred_forward_error_msg", "ordinary OOM"),
                None,
            )[2]
        calls = [0]
        ex._prepare_and_schedule_batch = lambda defer_gen_receives=False: (
            (calls.__setitem__(0, calls[0] + 1), (batch, None))[1]
            if calls[0] == 0
            else (None, None)
        )
        ex.event_loop = ex._executor_loop_overlap
        try:
            ex._event_loop_wrapper()
            return None
        except BaseException as exc:  # noqa: BLE001
            return exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        ioc_res = list(pool.map(_run_rank, range(2)))

    if case == "normal_exit":
        assert ioc_res == [None, None], ioc_res
        assert channels[0].responses == {19: [sentinel_resp]}
        assert executors[0] is not None and executors[0]._event_loop_error is None
        assert executors[0].shutdown_event.is_set()
    else:
        expected_exc = RuntimeError if case == "unilateral_fwd_fail" else CorruptedError
        assert all(isinstance(exc, expected_exc) for exc in ioc_res), (case, ioc_res)
        assert channels[0].responses == {}, (case, channels[0].responses)
        assert executors[0] is not None
        assert executors[0]._staged_responses == []
        assert executors[0]._staged_retirements == []
        assert isinstance(executors[0]._event_loop_error, expected_exc)
        assert executors[0].shutdown_event.is_set()
        with pytest.raises(RuntimeError):
            executors[0]._await_single_response(id=19, timeout=0.5)


def test_stage_disk_sync_adp_balance_runs_before_cp_schedule_disk_sync(monkeypatch) -> None:
    """I10: ADP balancing runs before CP schedule-disk-error sync when a rank fails scheduling."""
    from concurrent.futures import ThreadPoolExecutor

    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod
    from tensorrt_llm.runtime.kv_cache_manager_v2 import DiskPageFailedError

    make_ex, order = _make_stage_disk_sync_harness(
        monkeypatch,
        2,
        cp=True,
        on_vote=lambda _r, vals, _snap, tr: tr.append(f"cp_sync:{vals[0]}"),
    )
    tp_bar = threading.Barrier(2, timeout=3.0)

    def _run_rank(rank: int):
        ex = make_ex(rank, adp=True)
        ex.attention_dp_enable_balance = True
        ex.active_requests = []
        ex.inflight_req_ids = set()
        ex.ctx_decoder_batcher = None
        ex.adp_prefill_sync = None
        ex.is_encoder_decoder = False
        ex.enable_batch_waiting = False
        ex._check_helix_schedule = False
        ex._poll_encoder_steps = lambda: None
        ex._fetch_and_activate_new_requests = lambda: []
        ex._handle_control_request = lambda: None
        ex._disagg_coordinator = types.SimpleNamespace(
            start_deferred_gen_receives=lambda: None,
            prepare_context_schedulable=lambda _r: None,
            poll_gen_transfers=lambda: None,
            needs_post_poll_gen_cancellation=False,
            check_transfer_timeouts=lambda: None,
        )
        ex._progress_context_cancellations = lambda r: r
        ex._cancel_waiting_disagg_requests = lambda r: r
        ex._activate_completed_remote_tails = lambda: None
        ex._sweep_transfer_held_failures = lambda: None
        ex._finish_gen_requests_ended_by_first_token = lambda: None
        ex._init_iter_stats_if_sampled = lambda _n: None
        ex._pad_attention_dp_dummy_request = lambda: None
        ex._prefetch_for_context_requests = lambda: None
        ex._encoder_requests_in_arrival_order = lambda r: r
        ex._fit_encoder_requests_to_encoder_step = lambda r: r
        ex.scheduler = types.SimpleNamespace(
            schedule_request=(
                (lambda _r, _i: (_ for _ in ()).throw(DiskPageFailedError("r0 disk fail")))
                if rank == 0
                else (lambda _r, _i: py_executor_mod.SchedulerOutput([], [], [], [], [], 0))
            ),
            take_lost_kv_requests=lambda: [],
            uncharged_park_ids=frozenset(),
        )
        ex._balance_adp_requests = lambda ctx, _gen: (
            order[rank].append("tp_balance"),
            tp_bar.wait(),
            ctx,
        )[2]
        try:
            ex._prepare_and_schedule_batch()
            return None
        except BaseException as exc:  # noqa: BLE001
            return exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        res = list(pool.map(_run_rank, range(2)))
    assert all(isinstance(exc, DiskPageFailedError) for exc in res), res
    assert order[0] == ["tp_balance", "cp_sync:2"]
    assert order[1] == ["tp_balance", "cp_sync:0"]


def test_stage_disk_sync_cp_asymmetric_active_and_loop_head_errors(monkeypatch) -> None:
    """I11: CP peers with asymmetric active_requests and asymmetric TP handle_errors_synced align."""
    from concurrent.futures import ThreadPoolExecutor

    make_ex, collectives = _make_stage_disk_sync_harness(monkeypatch, 2, cp=True)
    local_flushes = [0, 0]

    def _run_rank(rank: int):
        ex = make_ex(rank, defer_kv_close=True, adp=True)
        # Asymmetric active_requests AND asymmetric TP-only handle_errors_synced across CP siblings.
        ex.active_requests = [Mock()] if rank == 0 else []
        ex._disagg_coordinator.handle_errors_synced = lambda r=rank: r == 0
        ex.kv_cache_manager = types.SimpleNamespace(
            enable_deferred_close=lambda *a, **kw: None,
            flush_deferred_closes=lambda: local_flushes.__setitem__(rank, local_flushes[rank] + 1),
        )
        batch = types.SimpleNamespace(
            encoder_requests=[],
            context_requests=[],
            generation_requests=[],
            paused_requests=[],
            all_requests=lambda: [],
        )
        step = [0]

        def _prep(defer_gen_receives=False):
            step[0] += 1
            return (None, None) if step[0] > 2 else (batch, None)

        ex._prepare_and_schedule_batch = _prep
        ex._can_queue = lambda _b: (step[0] == 1, False)
        ex._executor_loop_overlap()
        return "ok"

    with ThreadPoolExecutor(max_workers=2) as pool:
        res = list(pool.map(_run_rank, range(2)))
    assert res == ["ok", "ok"]
    assert collectives[0] == collectives[1]
    assert local_flushes[1] > local_flushes[0]


# Memory profiling gathers every response; serving does not.
@pytest.mark.parametrize("gather_all_responses", [False, True])
def test_attention_dp_nonfinite_errors_ride_on_the_batch_response_gather(
    gather_all_responses: bool,
) -> None:
    requests = [_sequence(i) for i in range(2)]
    batch = ScheduledRequests()
    batch.generation_requests = list(requests)
    executor, _ = _nonfinite_logits_executor(requests)
    executor.enable_attention_dp = True
    executor.dist = types.SimpleNamespace(rank=0, tp_size=2, pp_size=1, world_size=2)
    executor._merged_transfer_flush = None
    executor.gather_all_responses = gather_all_responses
    executor.capturable_guided_decoder = None
    executor.previous_batch = BatchState(
        scheduled_requests=batch,
        sample_state=SampleState(requests=requests, nonfinite_requests=list(requests)),
    )
    executor._update_v2_generation_resources = Mock()
    executor._handle_canceled_requests = Mock()
    executor.model_engine = types.SimpleNamespace(attn_metadata=None, kv_cache_dtype_byte_size=2.0)
    executor.enable_iter_perf_stats = False
    executor.enable_early_first_token_response = False
    executor.perf_manager = types.SimpleNamespace(get_timestamp=lambda: 0, enabled=False)
    executor._has_pending_preemption = Mock(return_value=False)
    executor._disagg_coordinator = Mock()
    # The real batch response path runs; only the transport and the release are stubbed.
    del executor._enqueue_responses
    events = []
    executor._gather_and_publish_responses = Mock(
        side_effect=lambda responses: events.append(("publish", list(responses)))
    )
    executor._terminate_request = Mock(
        side_effect=lambda request: events.append(("terminate", request))
    )

    # Every remaining request fails, so no later iteration would flush them.
    executor._process_previous_batch()

    (publish, published), *terminations = events
    assert publish == "publish"
    assert [(rid, r.error_msg) for rid, r in published] == [
        (0, NONFINITE_LOGITS_ERROR),
        (1, NONFINITE_LOGITS_ERROR),
    ]
    assert terminations == [("terminate", request) for request in requests]
    assert executor._merged_transfer_flush is None
    assert executor.active_requests == []


@pytest.mark.parametrize("declares_handoff", [False, True], ids=["undeclared", "declared"])
def test_worker_without_encoder_fails_only_the_unsupported_requests(declares_handoff):
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.modeling import (
        ModelingV2MiniMaxM31FlashNvfp4Sm107Dep,
    )
    from tensorrt_llm.inputs.multimodal import MultimodalItemMetadata, MultimodalParams
    from tensorrt_llm.inputs.registry import BaseMultimodalInputProcessor

    cls = ModelingV2MiniMaxM31FlashNvfp4Sm107Dep
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.model_config = ModelConfig(
        modeling_v2_target=cls,
        pretrained_config=PretrainedConfig(vision_config={}),
        disable_mm_encoder=True,
    )
    if declares_handoff:
        model.support_mm_disagg = True
    raw, embedded, generation, text = requests = [_make_admission_request(i) for i in range(4)]
    embedded.py_multimodal_data = MultimodalParams.from_embeddings(
        [torch.ones(1, 4)],
        MultimodalItemMetadata([("image", 0)], output_embedding_lengths=[1]),
        multimodal_positions=[0],
        multimodal_lengths=[1],
    ).multimodal_data
    raw.py_multimodal_data = {
        **embedded.py_multimodal_data,
        "image": {"pixel_values": torch.zeros(1)},
        "video": {"pixel_values_videos": torch.zeros(1)},
        "audio": {"input_audio_features": torch.zeros(1)},
    }
    generation.is_generation_only_request = True
    generation.py_multimodal_data = raw.py_multimodal_data
    text.py_multimodal_data = {
        "image": None,
        "mrope_config": {"mrope_position_deltas": torch.zeros(1, 1)},
    }
    executor = _make_admission_executor(model, requests)
    executor.model_engine.input_processor = Mock(spec=BaseMultimodalInputProcessor)

    expected = [embedded, generation, text] if declares_handoff else [generation, text]
    assert PyExecutor._fetch_and_activate_new_requests(executor) == expected
    assert executor.active_requests == expected
    errors = executor._handle_errors.call_args_list
    rejected = [raw] if declares_handoff else [raw, embedded]
    assert [call.kwargs for call in errors] == [
        {"requests": [request], "charge_budget": False} for request in rejected
    ]
    assert "no local multimodal encoder for image, video, audio" in errors[0].args[0]
    if not declares_handoff:
        assert "does not accept precomputed multimodal embeddings" in errors[1].args[0]


@pytest.mark.parametrize(
    "target",
    [
        "kimi_k31.kimi_k31_pro_nvfp4__sm_107__helix8.modeling:ModelingV2KimiK31ProNvfp4Sm107Helix8",
        "kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16.modeling:ModelingV2KimiK31ProNvfp4Sm107Dep16",
        "qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default.modeling:"
        "Qwen38FlashNextNvfp4Sm10xDefaultForConditionalGenerationV2",
    ],
    ids=["helix8", "dep16", "qwen-disabled"],
)
def test_generation_only_image_request_activated_without_local_tower(target, monkeypatch):
    cls = resolve_name(f"tensorrt_llm._torch.modeling_v2.models.{target}")
    if target.startswith("qwen4_exp."):
        config = ModelConfig(
            pretrained_config=PretrainedConfig(), disable_mm_encoder=True, modeling_v2_target=cls
        )
        decoder = Mock(model_config=config, config=config.pretrained_config)
        decoder.lm_head.num_embeddings = 8
        monkeypatch.setattr(cls, "llm_class", Mock(return_value=decoder))
        model = cls(config)
    else:
        model = cls.__new__(cls)
        torch.nn.Module.__init__(model)
        model.model_config = ModelConfig(modeling_v2_target=cls, disable_mm_encoder=True)
        model.model = types.SimpleNamespace(_vision=None)

    generation, context = [_make_admission_request(i) for i in range(2)]
    generation.is_generation_only_request = True
    for request in (generation, context):
        request.py_prompt_token_bound = 1
        request.py_multimodal_data = {"image": {"pixel_values": torch.zeros(1)}}
    executor = _make_admission_executor(model, [generation, context])

    assert PyExecutor._fetch_and_activate_new_requests(executor) == [generation]
    assert executor.active_requests == [generation]
    executor._handle_errors.assert_called_once()
    (message,), kwargs = executor._handle_errors.call_args
    assert "no local multimodal encoder for image" in message
    assert kwargs == {"requests": [context], "charge_budget": False}


@pytest.mark.parametrize(
    "target",
    [
        "kimi_k31_pro_nvfp4__sm_107__dep16.modeling:ModelingV2KimiK31ProNvfp4Sm107Dep16",
        "kimi_k31_pro_nvfp4__sm_107__tep8.modeling:ModelingV2KimiK31ProNvfp4Sm107Tep8",
    ],
    ids=["dep16", "tep8"],
)
def test_k31_target_without_tower_fails_only_the_image_request(target):
    cls = resolve_name(f"tensorrt_llm._torch.modeling_v2.models.kimi_k31.{target}")
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    # A checkpoint without vision_config: no tower, and disable_mm_encoder stays off.
    model.model_config = ModelConfig(modeling_v2_target=cls)
    model.model = types.SimpleNamespace(_vision=None)
    image, generation, text = requests = [_make_admission_request(i) for i in range(3)]
    for request in requests:
        request.py_prompt_token_bound = 1
    image.py_multimodal_data = {"image": {"pixel_values": torch.zeros(1)}}
    generation.is_generation_only_request = True
    generation.py_multimodal_data = image.py_multimodal_data
    executor = _make_admission_executor(model, requests)

    assert PyExecutor._fetch_and_activate_new_requests(executor) == [generation, text]
    executor._handle_errors.assert_called_once()
    (message,), kwargs = executor._handle_errors.call_args
    assert "this server runs no vision tower" in message
    assert kwargs == {"requests": [image], "charge_budget": False}


def test_encoder_prefill_worker_serves_text_on_the_qwen_composite(monkeypatch):
    cls = resolve_name(
        "tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default"
        ".modeling:Qwen38FlashNextNvfp4Sm10xDefaultForConditionalGenerationV2"
    )
    # The LLM arguments set disable_mm_encoder on a prefill worker under
    # TLLM_MULTIMODAL_DISAGGREGATED=1.
    config = ModelConfig(
        pretrained_config=PretrainedConfig(
            architectures=["Qwen4ExpForConditionalGeneration"], vision_config={}
        ),
        disable_mm_encoder=True,
        modeling_v2_target=cls,
    )
    decoder = Mock(model_config=config, config=config.pretrained_config)
    decoder.lm_head.num_embeddings = 8
    monkeypatch.setattr(cls, "llm_class", Mock(return_value=decoder))
    model = cls(config)
    assert not model.mm_encoders

    image, handoff, text = requests = [_make_admission_request(i) for i in range(3)]
    for request in requests:
        request.py_prompt_token_bound = 1
    image.py_multimodal_data = {"image": {"pixel_values": torch.zeros(1)}}
    handoff.py_multimodal_data = {"multimodal_embedding": torch.ones(1, 4)}
    executor = _make_admission_executor(model, requests)

    assert PyExecutor._fetch_and_activate_new_requests(executor) == [text]
    errors = executor._handle_errors.call_args_list
    assert [call.kwargs for call in errors] == [
        {"requests": [request], "charge_budget": False} for request in (image, handoff)
    ]
    assert "no local multimodal encoder for image" in errors[0].args[0]
    assert "does not accept precomputed multimodal embeddings" in errors[1].args[0]


def test_item_scheduling_skips_generation_only_raw_media() -> None:
    from _torch.modeling_v2.test_modeling_v2_multimodal import _model

    model = _model()
    tower = model.mm_encoders["vision"]
    tower.validate_request = Mock()
    generation, context = [_make_admission_request(i) for i in range(2)]
    generation.is_generation_only_request = True
    for request in (generation, context):
        request.py_prompt_token_bound = 1
        request.py_multimodal_data = {"image": {"pixel_values": torch.zeros(1)}}
    executor = _make_admission_executor(model, [generation, context])
    executor._mm_encoder_item_scheduling_enabled = True
    executor.model_engine.encoder_max_num_tokens = 16
    executor.model_engine.mm_encoder_output_budget_bytes = None
    executor.model_engine.bytes_per_mm_encoder_embedding = 0
    executor.scheduler = types.SimpleNamespace()

    admitted = PyExecutor._fetch_and_activate_new_requests(executor)

    tower.validate_request.assert_called_once_with(context)
    executor._handle_errors.assert_called_once_with(
        "The input processor did not return an item record with per-item output lengths",
        requests=[context],
        charge_budget=False,
    )
    assert admitted == executor.active_requests == [generation]


def test_model_validation_runs_after_the_sampler_and_before_the_budget() -> None:
    order = []
    model = types.SimpleNamespace(validate_request=lambda request: order.append("model"))
    executor = _make_admission_executor(model, [])
    executor.sampler.validate_request.side_effect = lambda request: order.append("sampler")
    executor._validate_request_budget.side_effect = lambda request: order.append("budget")

    PyExecutor._validate_request(executor, _make_admission_request(0))

    assert order == ["sampler", "model", "budget"]


@pytest.mark.parametrize(
    "model",
    [
        types.SimpleNamespace(),
        (Mock(spec=DecoderModelForCausalLM)),
        types.SimpleNamespace(validate_request=None),
        None,
    ],
    ids=["no_attribute", "spec_mock", "none_attribute", "no_model"],
)
def test_models_without_the_validation_hook_are_unaffected(model) -> None:
    requests = [_make_admission_request(i) for i in range(2)]
    executor = _make_admission_executor(model, requests)

    admitted = PyExecutor._fetch_and_activate_new_requests(executor)

    assert admitted == requests
    assert executor.active_requests == requests
    executor._handle_errors.assert_not_called()


@pytest.mark.parametrize("mode", ["standalone", "generation", "disabled"])
def test_full_model_requests_without_remote_handoff_are_unchanged(mode: str) -> None:
    executor, request = _make_remote_tail_executor_and_request(context_only=False)
    if mode == "standalone":
        request.py_disaggregated_params = None
        request.py_llm_request_type = LlmRequestType.LLMREQUEST_TYPE_CONTEXT_AND_GENERATION
    elif mode == "generation":
        request.py_llm_request_type = LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
    else:
        executor.model_engine.model.model.disagg_remote_tail_replay = False

    PyExecutor._configure_csa2_remote_tail(executor, request)

    assert request.py_csa2_remote_tail_mode is None
    assert request.py_csa2_remote_tail_start is None


@pytest.mark.parametrize(
    "prompt_len, transfer_end, context_end", [(64, 0, 64), (128, 0, 128), (256, 128, 128)]
)
def test_remote_tail_source_with_empty_prefix_remains_schedulable(
    prompt_len: int, transfer_end: int, context_end: int
) -> None:
    request = LlmRequest(
        request_id=41,
        max_new_tokens=16,
        input_tokens=list(range(prompt_len)),
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        draft_tokens=None,
    )
    request.py_csa2_remote_tail_mode = "source"
    request.py_csa2_remote_tail_start = transfer_end

    assert request.context_remaining_length == context_end
    request.context_chunk_size = context_end
    assert request.is_last_context_chunk
    request.move_to_next_context_chunk()
    assert request.context_remaining_length == 0
    assert request.py_csa2_remote_tail_start == transfer_end


@pytest.mark.parametrize(
    ("manager_cls", "enable_spec_decode"),
    [(None, False), (None, True), (KVCacheManager, True), (KVCacheManagerV2, True)],
)
@pytest.mark.parametrize("accepted", [False, True])
def test_disagg_generation_model_state_is_prepared_after_first_token(
    accepted: bool,
    manager_cls: type[KVCacheManager] | type[KVCacheManagerV2] | None,
    enable_spec_decode: bool,
) -> None:
    events = []
    request = types.SimpleNamespace(
        is_disagg_generation_transmission_complete=True,
        py_request_id=41,
        prompt_len=4097,
        py_beam_width=1,
        context_phase_params=types.SimpleNamespace(first_gen_tokens=[17], draft_tokens=None),
        add_new_token=lambda token, beam: events.append(("first_token", token, beam)),
    )
    target = types.SimpleNamespace(
        prepare_disagg_generation_request=lambda req: events.append(("target", req))
    )
    draft = types.SimpleNamespace(
        prepare_disagg_generation_request=lambda req: events.append(("draft", req))
    )
    executor = object.__new__(PyExecutor)
    executor.model_engine = types.SimpleNamespace(model=target, max_total_draft_tokens=0)
    executor.enable_spec_decode = enable_spec_decode
    executor.draft_model_engine = types.SimpleNamespace(model=draft)
    executor.resource_manager = types.SimpleNamespace(
        resource_managers={
            ResourceManagerType.SEQ_SLOT_MANAGER: Mock(),
            ResourceManagerType.KV_CACHE_MANAGER: object.__new__(manager_cls)
            if manager_cls is not None
            else None,
        }
    )
    executor.kv_cache_transceiver = None
    executor._disagg_coordinator = types.SimpleNamespace(
        completed_gen_receives=lambda batch: batch.generation_requests,
        try_finish_gen_receive=lambda req: True,
    )
    executor._setup_sampler_step = Mock()
    executor._update_sampler_state_for_disagg_gen_request = Mock(return_value=accepted)
    executor._maybe_prepend_logprobs_and_logits = Mock()
    PyExecutor._prepare_disagg_gen_transmission_complete(
        executor,
        types.SimpleNamespace(generation_requests=[request]),
    )
    if accepted:
        assert events == [("first_token", 17, 0), ("target", request), ("draft", request)]
    else:
        assert events == []


@pytest.mark.parametrize("enable_spec_decode", [False, True])
def test_disagg_generation_rebuilds_imported_cache_before_first_forward(
    enable_spec_decode: bool,
) -> None:
    events = []
    received = types.SimpleNamespace(
        is_disagg_generation_transmission_complete=True,
        py_request_id=41,
        context_phase_params=types.SimpleNamespace(first_gen_tokens=[17], draft_tokens=None),
    )
    terminated = types.SimpleNamespace(
        is_disagg_generation_transmission_complete=True,
        py_request_id=42,
        context_phase_params=types.SimpleNamespace(first_gen_tokens=[18], draft_tokens=None),
    )

    def setup_sampler_step(_requests):
        events.append(
            ("sampler", [req.py_request_id for req in _requests.context_requests_last_chunk])
        )
        # A failed sampler setup terminates the request before generation.
        terminated.is_disagg_generation_transmission_complete = False

    def finish_gen_receive(req):
        events.append(("finish", req.py_request_id))
        return False

    kv_cache_manager = types.SimpleNamespace(
        on_state_transfer_complete=lambda ids: events.append(("transfer", ids)),
        rebuild_disagg_imported_cache=lambda requests: events.append(
            ("rebuild", [req.py_request_id for req in requests])
        ),
    )
    executor = object.__new__(PyExecutor)
    executor.enable_spec_decode = enable_spec_decode
    executor.resource_manager = types.SimpleNamespace(
        resource_managers={
            ResourceManagerType.SEQ_SLOT_MANAGER: Mock(),
            ResourceManagerType.KV_CACHE_MANAGER: kv_cache_manager,
        }
    )
    executor._disagg_coordinator = types.SimpleNamespace(
        completed_gen_receives=lambda batch: batch.generation_requests,
        try_finish_gen_receive=finish_gen_receive,
    )
    executor._setup_sampler_step = setup_sampler_step

    PyExecutor._prepare_disagg_gen_transmission_complete(
        executor,
        types.SimpleNamespace(generation_requests=[received, terminated]),
    )

    transfer = [("transfer", [41, 42])] if enable_spec_decode else []
    assert events == [("sampler", [41, 42])] + transfer + [
        ("rebuild", [41]),
        ("finish", 41),
        ("finish", 42),
    ]


def test_free_request_resources_releases_target_and_draft_model_state() -> None:
    target, draft = Mock(), Mock()
    events = []
    sampler = Mock()
    sampler.release_request.side_effect = lambda request: events.append(request.py_seq_slot)
    executor = object.__new__(PyExecutor)
    executor.sampler = sampler
    executor.model_engine = types.SimpleNamespace(model=target)
    executor.draft_model_engine = types.SimpleNamespace(model=draft)
    executor.resource_manager = Mock()
    executor.kv_connector_manager = None
    executor._prefetched_request_ids = {41}
    executor.enable_attention_dp = False
    executor._disagg_coordinator = Mock()
    request = LlmRequest(
        request_id=41,
        max_new_tokens=1,
        input_tokens=[1],
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        seq_slot=3,
    )
    executor.resource_manager.free_resources.side_effect = lambda req: setattr(
        req, "py_seq_slot", None
    )
    PyExecutor._free_request_resources(
        executor,
        request,
    )
    sampler.release_request.assert_called_once_with(request)
    assert events == [3]
    target.release_request_state.assert_called_once_with(41)
    draft.release_request_state.assert_called_once_with(41)
    assert not executor._prefetched_request_ids


@pytest.mark.parametrize("is_v2", [False, True])
@pytest.mark.parametrize("forward_fails", [False, True])
def test_forward_step_updates_kv_after_model_stream_join(is_v2: bool, forward_fails: bool) -> None:
    batch = ScheduledRequests()
    events = []
    logits = object()

    def forward(*args: object, **kwargs: object) -> object:
        events.append("forward")
        if forward_fails:
            raise RuntimeError("forward failed")
        return logits

    caller_stream = Mock()
    caller_stream.wait_event.side_effect = lambda event: events.append("join")
    kv_cache_manager = Mock()

    def update_forward_resources(
        scheduled_batch: ScheduledRequests, *, wait_for_input_copy: Callable[[], None]
    ) -> None:
        wait_for_input_copy()
        events.append("history")

    kv_cache_manager.update_forward_resources.side_effect = update_forward_resources
    executor = _forward_step_executor(types.SimpleNamespace(route_capture=None, forward=forward))
    executor.kv_cache_manager = kv_cache_manager
    executor._is_kv_manager_v2 = is_v2
    executor._wait_for_model_engine_input_copy = Mock(
        side_effect=lambda: events.append("input_copy")
    )
    with (
        patch("torch.cuda.current_stream", return_value=caller_stream),
        patch("torch.cuda.stream", return_value=nullcontext()),
        patch(
            "tensorrt_llm._torch.pyexecutor.py_executor.current_cuda_stream",
            return_value=caller_stream,
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor.py_executor.CudaStreamScope",
            return_value=nullcontext(),
        ),
        patch("tensorrt_llm._torch.pyexecutor.py_executor.ExpertStatistic.set_iter"),
    ):
        result = PyExecutor._forward_step(executor, batch)
    if forward_fails:
        assert result is None
        assert events == ["forward"]
        executor._handle_errors.assert_called_once_with("forward failed")
    else:
        assert result is logits
        assert events == ["forward", "join"] + (["input_copy", "history"] if is_v2 else [])
        executor._handle_errors.assert_not_called()
    if is_v2 and not forward_fails:
        kv_cache_manager.update_forward_resources.assert_called_once_with(
            batch, wait_for_input_copy=executor._wait_for_model_engine_input_copy
        )
    else:
        kv_cache_manager.update_forward_resources.assert_not_called()
        executor._wait_for_model_engine_input_copy.assert_not_called()


class MockPyExecutor:
    """A mock PyExecutor class for testing request handling logic.

    This mock contains only the attributes and methods needed to test
    the _handle_special_queue_items functionality.
    """

    def __init__(self, dist):
        self.dist = dist
        self.canceled_req_ids = []
        self.control_requests = []
        self.request_accumulated = []
        self.is_shutdown = False
        self.expected_num_active_requests = 0
        self.new_active_requests_queue_latency_ms = 0.0
        self.waiting_queue = FCFSWaitingQueue()

    def _handle_special_queue_items(self, new_requests):
        """Handle special signals.

        This method mirrors PyExecutor._handle_special_queue_items.
        """
        accepted_new_requests = []
        for idx, req_item in enumerate(new_requests):
            if req_item.is_shutdown_request:
                self.is_shutdown = True
                break
            elif req_item.is_canceled_request:
                self.canceled_req_ids.append(req_item.id)
            elif req_item.is_control_request:
                self.control_requests.append(req_item)
                if self.dist.rank == 0:
                    self.request_accumulated.extend(new_requests[idx + 1 :])
                break
            else:
                accepted_new_requests.append(req_item)

        return accepted_new_requests

    def update_waiting_queue(self):
        """Update waiting queue to remove canceled requests.

        This method mirrors PyExecutor._handle_canceled_requests.
        """
        if self.canceled_req_ids:
            canceled_set = set(self.canceled_req_ids)
            self.waiting_queue.remove_by_ids(canceled_set)

    def clear_canceled_req_ids(self):
        """Clear the list of canceled request IDs."""
        self.canceled_req_ids.clear()

    def get_canceled_req_ids(self):
        """Get the list of canceled request IDs."""
        return self.canceled_req_ids

    def get_canceled_req_ids_size(self):
        """Get the number of canceled request IDs."""
        return len(self.canceled_req_ids)

    def get_expected_num_active_requests(self):
        """Get the expected number of active requests."""
        return self.expected_num_active_requests

    def get_waiting_queue_size(self):
        """Get the size of the waiting queue."""
        return len(self.waiting_queue)

    def _get_new_active_requests_queue_latency(self):
        """Get the queue latency for new active requests."""
        return self.new_active_requests_queue_latency_ms


@pytest.fixture
def mock_dist():
    """Create a mock Distributed instance for testing."""
    mock_dist = Mock()
    mock_dist.rank = 0
    mock_dist.tp_size = 1
    return mock_dist


def _make_encoder_step_executor(tp_size=1):
    executor = make_partial_executor(
        is_encoder_decoder=True,
        encoder_launch_executor=Mock(),
        _run_encoder_step_unchecked=Mock(),
        _handle_errors=Mock(),
    )
    executor.dist.tp_size = tp_size
    return executor


def _encoder_decoder_runner(batch_sizes, *, pad_to_limit):
    runner = object.__new__(EncoderDecoderRunner)
    runner._encoder_stage = types.SimpleNamespace(
        _encoder_graph_batch_sizes=tuple(batch_sizes),
        _encoder_graph_pad_to_limit=pad_to_limit,
    )
    return runner


def _make_encoder_batch_wait_executor(
    graph_config, runner_batch_sizes, *, pad_to_limit=False, encoder_max_batch_size=8
):
    engine = object.__new__(ModelEngine)
    engine._cleanup_done = True
    engine._runner = _encoder_decoder_runner(runner_batch_sizes, pad_to_limit=pad_to_limit)
    return make_partial_executor(
        is_encoder_decoder=True,
        llm_args=types.SimpleNamespace(
            encoder_cuda_graph_config=graph_config,
            encoder_max_batch_size=encoder_max_batch_size,
        ),
        model_engine=engine,
        max_batch_size=32,
        batch_wait_timeout_iters=48,
    )


def _make_encoder_request(request_id):
    return types.SimpleNamespace(
        request_id=request_id,
        state=LlmRequestState.ENCODER_INIT,
        encoder_output_len=4,
    )


def test_encoder_graph_warmup_uses_runtime_encoder_stream():
    executor = make_partial_executor(is_encoder_decoder=True, device_id=3, model_engine=Mock())
    stream_context = MagicMock()

    with (
        patch("torch.cuda.set_device") as set_device,
        patch("torch.cuda.stream", return_value=stream_context) as cuda_stream,
    ):
        executor._warmup_encoder_cuda_graphs_enc_dec()

    set_device.assert_called_once_with(3)
    cuda_stream.assert_called_once_with(executor.encoder_stream)
    executor.model_engine.warmup_encoder.assert_called_once_with(executor.resource_manager)


def test_warmup_scope_enters_every_engine_and_nests():
    """Both engines warm up inside the executor's scope; a failing inner scope keeps the outer one."""
    events = []

    class _Engine:
        def __init__(self, name):
            self.name = name

        @contextmanager
        def warmup_scope(self):
            events.append(("enter", self.name))
            try:
                yield
            finally:
                events.append(("exit", self.name))

    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor.dense_dwdp_manager = None
    executor.model_engine = _Engine("target")
    executor.draft_model_engine = _Engine("draft")

    with executor.warmup_scope():
        with pytest.raises(RuntimeError):
            with executor.warmup_scope():
                raise RuntimeError("warmup failure")
        assert executor.is_warmup

    assert not executor.is_warmup
    assert events == [
        ("enter", "target"),
        ("enter", "draft"),
        ("enter", "target"),
        ("enter", "draft"),
        ("exit", "draft"),
        ("exit", "target"),
        ("exit", "draft"),
        ("exit", "target"),
    ]


@pytest.mark.parametrize(
    "runner_batch_sizes,config_batch_sizes,num_requests,expected",
    [
        # A feature encoder leaves num_tokens / seq_lens unset, so gating this
        # path on them would skip microbatch admission entirely.
        ([1, 2, 4, 8], None, 12, 8),
        # The runner's list is authoritative: the engine filters the configured
        # sizes by the scheduler's encoder-batch bound, so the config alone can
        # name sizes that were never captured.
        ([1, 2, 3, 4], [1, 2, 3, 4, 8], 6, 4),
    ],
)
def test_encoder_microbatch_admission_uses_resolved_feature_batch_sizes(
    runner_batch_sizes, config_batch_sizes, num_requests, expected
):
    """Feature admission targets the runner's resolved sizes, not the configured ones."""
    executor = _make_encoder_batch_wait_executor(
        EncodeCudaGraphConfig(enable_padding=True), runner_batch_sizes
    )
    if config_batch_sizes is not None:
        executor.llm_args.encoder_cuda_graph_config.batch_sizes = config_batch_sizes
    encoder_requests = [object() for _ in range(num_requests)]

    scheduled = executor._waiting_encoder_requests(
        encoder_requests,
        [],
        [object()] * 20,
    )

    assert scheduled == encoder_requests[:expected]
    assert executor.encoder_batch_wait_iters_count == 0


def test_encoder_microbatch_admission_skips_uncaptured_padded_size():
    """Feature admission never targets a batch size the runner did not capture."""
    # An `encoder_max_batch_size` above `max_batch_size` leaves a captured
    # bucket beyond the admission limit. Padding admission up to the limit
    # itself is a token-path move: a feature batch of 8 would have to pad to
    # the captured 16, which `pad_batch` refuses, so it must target 4 instead.
    executor = _make_encoder_batch_wait_executor(
        EncodeCudaGraphConfig(enable_padding=True), [1, 2, 4, 16], encoder_max_batch_size=16
    )
    executor.max_batch_size = 8
    encoder_requests = [object() for _ in range(12)]

    scheduled = executor._waiting_encoder_requests(encoder_requests, [], [object()] * 2)

    assert scheduled == encoder_requests[:4]
    assert executor.encoder_batch_wait_iters_count == 0


def test_encoder_microbatch_admission_ignores_disabled_feature_runner():
    """A runner that declined capture must not make admission wait on unreplayable shapes."""
    # supported_batch_sizes stays populated from the config even when capture
    # was declined (TP > 1, or no bucket fits), so waiting on those shapes
    # would stall a batch that can only ever run eager. With no decoder work
    # the request must be released immediately instead.
    executor = _make_encoder_batch_wait_executor(EncodeCudaGraphConfig(enable_padding=True), ())
    executor.batch_wait_max_tokens_ratio = 0.5
    executor.max_num_tokens = 32
    encoder_requests = [_make_encoder_request(0)]

    scheduled = executor._waiting_encoder_requests(encoder_requests, [], [])

    assert scheduled == encoder_requests
    assert executor.encoder_batch_wait_iters_count == 0


def test_encoder_microbatch_graph_admission_boundaries():
    batch_sizes = [1, 2, 4, 8]
    graph_config = types.SimpleNamespace(
        batch_sizes=batch_sizes, enable_padding=True, num_tokens=[96], seq_lens=[512]
    )
    executor = _make_encoder_batch_wait_executor(graph_config, batch_sizes, pad_to_limit=True)
    encoder_requests = [object()] * 7
    scheduled = executor._waiting_encoder_requests(
        encoder_requests,
        [],
        [object()] * 24,
    )
    assert scheduled == []
    assert executor.encoder_batch_wait_iters_count == 1

    executor = _make_encoder_batch_wait_executor(graph_config, batch_sizes, pad_to_limit=True)
    encoder_requests = [object() for _ in range(12)]
    scheduled = executor._waiting_encoder_requests(
        encoder_requests,
        [],
        [object()] * 20,
    )
    assert scheduled == encoder_requests[:8]
    assert executor.encoder_batch_wait_iters_count == 0

    deadline_batch_sizes = [1, 3, 6]
    deadline_graph_config = types.SimpleNamespace(
        batch_sizes=deadline_batch_sizes, enable_padding=True, num_tokens=[96], seq_lens=[512]
    )
    executor = _make_encoder_batch_wait_executor(
        deadline_graph_config, deadline_batch_sizes, pad_to_limit=True
    )
    executor.encoder_batch_wait_iters_count = executor.batch_wait_timeout_iters
    encoder_requests = [object() for _ in range(5)]
    scheduled = executor._waiting_encoder_requests(
        encoder_requests,
        [],
        [],
    )
    assert scheduled == encoder_requests[:3]
    assert executor.encoder_batch_wait_iters_count == 0

    executor = _make_encoder_batch_wait_executor(graph_config, batch_sizes, pad_to_limit=True)
    executor.encoder_batch_wait_iters_count = executor.batch_wait_timeout_iters
    encoder_requests = [object() for _ in range(8)]
    scheduled = executor._waiting_encoder_requests(
        encoder_requests,
        [],
        [object() for _ in range(25)],
    )
    assert scheduled == []
    assert executor.encoder_batch_wait_iters_count == executor.batch_wait_timeout_iters + 1

    scheduled = executor._waiting_encoder_requests(
        encoder_requests,
        [],
        [object() for _ in range(24)],
    )

    assert scheduled == encoder_requests
    assert executor.encoder_batch_wait_iters_count == 0


def test_encoder_fallback_distinguishes_inflight_encoder_and_decoder_work():
    engine = object.__new__(ModelEngine)
    engine._cleanup_done = True
    engine._runner = None
    engine.encoder_batch_size = 8
    engine.encoder_max_num_tokens = 32
    executor = make_partial_executor(
        is_encoder_decoder=True,
        llm_args=types.SimpleNamespace(encoder_cuda_graph_config=None, encoder_max_batch_size=None),
        model_engine=engine,
        batch_wait_timeout_iters=48,
        batch_wait_max_tokens_ratio=0.5,
        max_num_tokens=32,
    )
    encoder_requests = [_make_encoder_request(1)]
    inflight_encoder_request = _make_encoder_request(2)
    executor.active_requests.append(inflight_encoder_request)
    executor.inflight_req_ids.insert(inflight_encoder_request.request_id)

    scheduled = executor._waiting_encoder_requests(encoder_requests, [], [])
    assert scheduled == encoder_requests
    assert executor.encoder_batch_wait_iters_count == 0

    decoder_request = types.SimpleNamespace(
        request_id=3,
        state=LlmRequestState.GENERATION_IN_PROGRESS,
    )
    executor.active_requests = [decoder_request]
    executor.inflight_req_ids.erase(inflight_encoder_request.request_id)
    executor.inflight_req_ids.insert(decoder_request.request_id)

    scheduled = executor._waiting_encoder_requests(encoder_requests, [], [])
    assert scheduled == []
    assert executor.encoder_batch_wait_iters_count == 1


def test_async_encoder_step_lifecycle():
    ready_event = Mock()
    ready_event.query.side_effect = [False, True]
    result = EncoderStepResult(
        hidden_states=torch.arange(12).reshape(6, 2),
        sequence_lengths=[2, 4],
        ready_event=ready_event,
    )
    future = Mock()
    future.result.return_value = result
    executor = _make_encoder_step_executor()
    executor.encoder_launch_executor.submit.return_value = future
    executor._publish_encoder_step = Mock()
    active_request = types.SimpleNamespace(
        request_id=11,
        state=LlmRequestState.ENCODER_INIT,
    )
    completed_request = types.SimpleNamespace(
        request_id=12,
        state=LlmRequestState.GENERATION_COMPLETE,
    )
    requests = [active_request, completed_request]
    executor._publish_encoder_step.side_effect = lambda encoder_requests, encoder_result: (
        PyExecutor._publish_encoder_step(
            executor,
            encoder_requests,
            encoder_result,
        )
    )

    # The launch is joined inline (https://nvbugs/6683840); publication stays
    # asynchronous, waiting on ready_event rather than the future.
    executor._submit_encoder_step(requests)

    future.result.assert_called_once_with()
    future.done.assert_not_called()
    ready_event.query.assert_not_called()
    executor._publish_encoder_step.assert_not_called()
    assert set(executor.inflight_req_ids) == {11, 12}
    assert len(executor.pending_encoder_steps) == 1
    executor.encoder_launch_executor.submit.assert_called_once_with(
        executor._run_encoder_step_unchecked,
        requests,
    )

    executor._poll_encoder_steps()
    future.result.assert_called_once_with()
    ready_event.query.assert_called_once_with()
    executor._publish_encoder_step.assert_not_called()
    assert set(executor.inflight_req_ids) == {11, 12}
    assert len(executor.pending_encoder_steps) == 1

    executor._poll_encoder_steps()
    future.result.assert_called_once_with()
    assert ready_event.query.call_count == 2
    executor._publish_encoder_step.assert_called_once_with(requests, result)
    assert set(executor.inflight_req_ids) == set()
    assert executor.pending_encoder_steps == []
    assert active_request.state == LlmRequestState.CONTEXT_INIT
    assert active_request.py_encoder_output_ready_event is ready_event
    assert torch.equal(active_request.py_encoder_output, result.hidden_states[:2])
    assert completed_request.state == LlmRequestState.GENERATION_COMPLETE
    assert not hasattr(completed_request, "py_encoder_output")

    encoder_output = Mock()
    active_request.py_encoder_output = encoder_output
    scheduled_requests = types.SimpleNamespace(context_requests=[active_request])
    executor._attach_encoder_output_to_execution_stream(scheduled_requests)

    executor.execution_stream.wait_event.assert_not_called()
    encoder_output.record_stream.assert_called_once_with(executor.execution_stream)
    assert active_request.py_encoder_output_ready_event is None


@pytest.mark.usefixtures("host_completion_mode")
def test_an_encoder_step_returns_a_ready_event_that_blocks_under_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run the encoder step's producer on substituted CUDA bindings.

    The TP encoder paths wait on the step's ready event from the host, so the producer creates
    it through the host-completion factory, which makes it blocking under ``auto``. It records
    the event on the encoder stream after the encoder's forward and returns that same event.
    """
    operations = []
    event = Mock()
    event.record.side_effect = lambda stream: operations.append(("record", stream))
    factory = Mock(side_effect=lambda **kwargs: operations.append(("event", kwargs)) or event)
    monkeypatch.setattr(torch.cuda, "Event", factory)
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    hidden_states, sequence_lengths = object(), object()

    def forward_encoder(
        requests: list[object], *, resource_manager: object
    ) -> tuple[object, object]:
        operations.append("forward")
        return hidden_states, sequence_lengths

    executor = types.SimpleNamespace(
        device_id=0,
        encoder_stream=object(),
        resource_manager=object(),
        model_engine=types.SimpleNamespace(forward_encoder=forward_encoder),
    )

    result = PyExecutor._run_encoder_step_unchecked(executor, [object()])

    factory.assert_called_once_with(blocking=True)
    assert operations == [
        "forward",
        ("event", {"blocking": True}),
        ("record", executor.encoder_stream),
    ]
    assert result.ready_event is event
    assert result.hidden_states is hidden_states
    assert result.sequence_lengths is sequence_lengths


def test_tp_encoder_step_synchronizes_and_publishes_inline():
    call_order = []
    execution_stream = Mock()
    encoder_stream = Mock()
    encoder_stream.wait_stream.side_effect = lambda stream: call_order.append("wait_stream")
    ready_event = Mock()
    ready_event.synchronize.side_effect = lambda: call_order.append("synchronize")
    result = EncoderStepResult(
        hidden_states=torch.empty((1, 2)),
        sequence_lengths=[1],
        ready_event=ready_event,
    )
    future = Mock()
    future.result.side_effect = lambda: (call_order.append("result"), result)[1]
    executor = _make_encoder_step_executor(tp_size=2)
    executor.encoder_launch_executor.submit.return_value = future
    executor._publish_encoder_step = Mock()
    executor.execution_stream = execution_stream
    executor.encoder_stream = encoder_stream
    executor._publish_encoder_step.side_effect = lambda requests, encoder_result: call_order.append(
        "publish"
    )
    request = types.SimpleNamespace(request_id=13, state=LlmRequestState.ENCODER_INIT)

    executor._submit_encoder_step([request])

    assert call_order == ["wait_stream", "result", "synchronize", "publish"]
    encoder_stream.wait_stream.assert_called_once_with(execution_stream)
    assert set(executor.inflight_req_ids) == set()
    assert executor.pending_encoder_steps == []


_ENCODER_HIDDEN_SIZE = 4


def _make_encoder_decoder_request(request_id, encoder_input, encoder_len):
    if encoder_input == "token":
        encoder_kwargs = {"encoder_input_tokens": list(range(1, encoder_len + 1))}
    else:
        # The encoder downsamples features, so the output length is explicit.
        encoder_kwargs = {
            "encoder_input_features": torch.ones(2 * encoder_len, 8),
            "encoder_output_len": encoder_len,
        }
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=8,
        input_tokens=[1, 2, 3],
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        **encoder_kwargs,
    )


def _run_encoder_step_and_poll(
    executor, requests, *, sync=False, launch_error=None, hidden_states=True
):
    """Run one encoder step whose ready event has completed, then poll it."""
    lengths = [request.encoder_output_len for request in requests]
    ready_event = Mock()
    ready_event.query.return_value = True
    result = EncoderStepResult(
        hidden_states=torch.randn(sum(lengths), _ENCODER_HIDDEN_SIZE) if hidden_states else None,
        sequence_lengths=lengths,
        ready_event=ready_event,
    )
    future = Mock()
    future.result.return_value = result
    future.result.side_effect = launch_error
    executor.encoder_launch_executor.submit.return_value = future
    if sync:
        executor._run_encoder_step(requests)
    else:
        executor._submit_encoder_step(requests)
        executor._poll_encoder_steps()
    executor.encoder_launch_executor.submit.reset_mock(return_value=True)
    return result


def _cancel_requests(executor, requests):
    executor.active_requests = list(requests)
    executor.canceled_req_ids = [request.py_request_id for request in requests]
    executor._handle_canceled_requests()


def _cross_kv_reservation(request):
    """Return what V2 admission and the V1 cross manager reserve for a context step."""
    v1_manager = object.__new__(KVCacheManager)
    v1_manager._preprepared_dummy_request_ids = set()
    v1_manager.kv_connector_manager = None
    return (
        KVCacheV2Scheduler._needs_cross_context_allocation(request),
        v1_manager._context_seq_len(request, is_cross=True),
    )


def _forward_context_step(executor, requests):
    batch = types.SimpleNamespace(context_requests=list(requests))
    executor._attach_encoder_output_to_execution_stream(batch)
    executor._mark_cross_kv_projection_consumed(batch)


@pytest.fixture
def recorded_streams():
    """Record ``Tensor.record_stream`` calls, which CPU tensors do not support."""
    calls = []

    def record_stream(tensor, stream):
        calls.append((tensor.data_ptr(), stream))

    with patch.object(torch.Tensor, "record_stream", record_stream):
        yield calls


@pytest.mark.parametrize("encoder_input", ["token", "feature"])
@pytest.mark.parametrize(
    "tp_size, sync", [(1, False), (2, False), (1, True)], ids=["tp1_async", "tp2_inline", "sync"]
)
def test_published_output_is_consumed_once(encoder_input, tp_size, sync, recorded_streams):
    request = _make_encoder_decoder_request(1, encoder_input, 5)
    executor = _make_encoder_step_executor(tp_size)

    result = _run_encoder_step_and_poll(executor, [request], sync=sync)

    assert request.state == LlmRequestState.CONTEXT_INIT
    assert torch.equal(request.py_encoder_output, result.hidden_states)
    assert set(executor.inflight_req_ids) == set()
    assert executor.pending_encoder_steps == []
    assert _cross_kv_reservation(request) == (True, 5)

    output_ptr = request.py_encoder_output.data_ptr()
    _forward_context_step(executor, [request])

    assert recorded_streams == [(output_ptr, executor.execution_stream)]
    assert request.py_encoder_output is None
    assert request.py_encoder_output_ready_event is None
    assert _cross_kv_reservation(request) == (False, None)

    # Later chunks and decode steps neither project nor reserve cross-KV again.
    _forward_context_step(executor, [request])
    assert len(recorded_streams) == 1
    assert _cross_kv_reservation(request) == (False, None)


def test_cancel_before_submission_leaves_the_encoder_window():
    request = _make_encoder_decoder_request(1, "token", 4)
    scheduler = object.__new__(KVCacheV2Scheduler)
    scheduler.no_schedule_until_state = LlmRequestState.ENCODER_INIT
    scheduler.no_schedule_after_state = LlmRequestState.GENERATION_TO_COMPLETE
    assert scheduler.is_request_in_schedulable_state(request)

    _cancel_requests(_make_encoder_step_executor(), [request])

    assert request.is_finished
    assert not scheduler.is_request_in_schedulable_state(request)


@pytest.mark.parametrize("encoder_input", ["token", "feature"])
def test_cancel_while_step_pending_is_not_revived(encoder_input):
    requests = [
        _make_encoder_decoder_request(i, encoder_input, length)
        for i, length in ((1, 2), (2, 3), (3, 4))
    ]
    first, cancelled, last = requests
    executor = _make_encoder_step_executor()
    future = Mock()
    executor.encoder_launch_executor.submit.return_value = future
    ready_event = Mock()
    ready_event.query.return_value = False
    hidden_states = torch.randn(9, _ENCODER_HIDDEN_SIZE)
    future.result.return_value = EncoderStepResult(hidden_states, [2, 3, 4], ready_event)

    executor._submit_encoder_step(requests)
    _cancel_requests(executor, [cancelled])
    assert cancelled.is_finished
    executor._poll_encoder_steps()
    assert set(executor.inflight_req_ids) == {1, 2, 3}

    ready_event.query.return_value = True
    executor._poll_encoder_steps()

    assert set(executor.inflight_req_ids) == set()
    assert executor.pending_encoder_steps == []
    assert torch.equal(first.py_encoder_output, hidden_states[0:2])
    assert torch.equal(last.py_encoder_output, hidden_states[5:9])
    assert first.state == last.state == LlmRequestState.CONTEXT_INIT
    assert cancelled.state == LlmRequestState.GENERATION_COMPLETE
    assert cancelled.py_encoder_output is None
    assert cancelled.py_encoder_output_ready_event is None


@pytest.mark.parametrize(
    "tp_size, sync", [(1, False), (2, False), (1, True)], ids=["tp1_async", "tp2_inline", "sync"]
)
@pytest.mark.parametrize("failure", ["launch", "publish"])
def test_encoder_failure_fails_only_unfinished_requests(tp_size, sync, failure):
    unfinished, cancelled = (
        _make_encoder_decoder_request(1, "token", 2),
        _make_encoder_decoder_request(2, "token", 3),
    )
    executor = _make_encoder_step_executor(tp_size)
    _cancel_requests(executor, [cancelled])

    _run_encoder_step_and_poll(
        executor,
        [unfinished, cancelled],
        sync=sync,
        launch_error=RuntimeError("encoder failed") if failure == "launch" else None,
        hidden_states=failure != "publish",
    )

    executor._handle_errors.assert_called_once()
    failed = executor._handle_errors.call_args.kwargs["requests"]
    assert [request.py_request_id for request in failed] == [1]
    assert set(executor.inflight_req_ids) == set()
    assert executor.pending_encoder_steps == []
    for request in (unfinished, cancelled):
        assert request.py_encoder_output is None
        assert request.py_encoder_output_ready_event is None


@pytest.mark.parametrize("encoder_input", ["token", "feature"])
@pytest.mark.parametrize("pause", ["v1_pause", "v2_recompute"])
def test_recompute_projects_cross_kv_once_per_cycle(encoder_input, pause, recorded_streams):
    request = _make_encoder_decoder_request(1, encoder_input, 5)
    executor = _make_encoder_step_executor()

    for cycle in range(2):
        _run_encoder_step_and_poll(executor, [request])
        assert request.state == LlmRequestState.CONTEXT_INIT
        assert _cross_kv_reservation(request) == (True, 5)

        _forward_context_step(executor, [request])
        assert len(recorded_streams) == cycle + 1
        assert _cross_kv_reservation(request) == (False, None)

        request.context_chunk_size = request.context_remaining_length
        request.move_to_next_context_chunk()
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
        request.add_new_token(9, 0)
        if pause == "v1_pause":
            executor._pause_requests([request])
        else:
            executor._pause_recompute_request(request)

        # Back in ENCODER_INIT, the request reaches no reader of the skip
        # flag until the next publish resets it.
        assert request.state == LlmRequestState.ENCODER_INIT
        assert request.py_encoder_output is None
        assert split_encoder_from_decoder_context_requests([request]) == ([request], [])


def test_recompute_active_requests_rejects_encoder_decoder() -> None:
    executor = _make_encoder_step_executor()

    with pytest.raises(NotImplementedError, match="encoder-decoder"):
        executor.recompute_active_requests()


def test_request_terminated_before_first_context_releases_packed_output(recorded_streams):
    cancelled, sibling = (
        _make_encoder_decoder_request(1, "token", 3),
        _make_encoder_decoder_request(2, "token", 5),
    )
    executor = _make_encoder_step_executor()
    packed = StorageWeakRef(
        _run_encoder_step_and_poll(executor, [cancelled, sibling]).hidden_states.untyped_storage()
    )

    _cancel_requests(executor, [cancelled])
    _forward_context_step(executor, [sibling])
    gc.collect()
    assert not packed.expired()

    executor._do_terminate_request(cancelled)
    gc.collect()

    assert packed.expired()


@pytest.fixture
def mock_executor(mock_dist):
    """Create a MockPyExecutor instance for testing."""
    return MockPyExecutor(dist=mock_dist)


def test_handle_special_queue_items(mock_executor):
    """Test special queue item handling."""
    # Create a mock request
    mock_request = Mock()
    if hasattr(mock_request, "sampling_config"):
        delattr(mock_request, "sampling_config")

    normal_req = RequestQueueItem(1, mock_request)
    cancel_req = RequestQueueItem(2, is_canceled_request=True)
    shutdown_req = RequestQueueItem(SHUTDOWN_REQUEST_ID)

    requests = [normal_req, cancel_req, shutdown_req]

    valid_requests = mock_executor._handle_special_queue_items(requests)

    assert len(valid_requests) == 1
    assert valid_requests[0] == normal_req
    assert mock_executor.is_shutdown
    assert 2 in mock_executor.canceled_req_ids


def test_clear_canceled_req_ids(mock_executor):
    """Test clearing canceled request IDs."""
    mock_executor.canceled_req_ids = [1, 2, 3]
    assert len(mock_executor.canceled_req_ids) == 3

    mock_executor.clear_canceled_req_ids()

    assert len(mock_executor.canceled_req_ids) == 0


def test_update_waiting_queue(mock_executor):
    """Test updating waiting queue to remove canceled requests."""
    items = [
        RequestQueueItem(1, Mock()),
        RequestQueueItem(2, Mock()),
        RequestQueueItem(3, Mock()),
    ]
    mock_executor.waiting_queue.add_requests(items)
    mock_executor.canceled_req_ids = [2]

    mock_executor.update_waiting_queue()

    assert len(mock_executor.waiting_queue) == 2
    remaining_ids = [item.id for item in mock_executor.waiting_queue]
    assert 1 in remaining_ids
    assert 3 in remaining_ids
    assert 2 not in remaining_ids


def test_getter_methods(mock_executor):
    """Test various getter methods."""
    # Test initial values
    assert mock_executor._get_new_active_requests_queue_latency() == 0
    assert mock_executor.get_expected_num_active_requests() == 0
    assert mock_executor.get_canceled_req_ids_size() == 0
    assert mock_executor.get_canceled_req_ids() == []
    assert mock_executor.get_waiting_queue_size() == 0

    # Add some data and test
    mock_executor.canceled_req_ids = [3, 4]
    mock_executor.expected_num_active_requests = 5
    mock_executor.new_active_requests_queue_latency_ms = 10.5
    mock_executor.waiting_queue.add_request(RequestQueueItem(1, Mock()))

    assert mock_executor.get_canceled_req_ids_size() == 2
    assert mock_executor.get_canceled_req_ids() == [3, 4]
    assert mock_executor.get_expected_num_active_requests() == 5
    assert mock_executor._get_new_active_requests_queue_latency() == 10.5
    assert mock_executor.get_waiting_queue_size() == 1


def _make_executor_with_kv_cache_manager(kv_cache_manager: object | None) -> PyExecutor:
    executor = PyExecutor.__new__(PyExecutor)
    executor.kv_cache_transceiver = None
    executor.kv_connector_manager = None
    executor.dense_dwdp_manager = None
    executor.resource_manager = Mock()
    executor.resource_manager.resource_managers = {
        ResourceManagerType.KV_CACHE_MANAGER: kv_cache_manager
    }
    executor.enable_attention_dp = False
    executor.kv_cache_transceiver = None
    executor._kv_connector_deadlines = {}
    executor.adp_router = Mock(exclude_retiring_requests=False)
    executor._fetch_hint_enabled = False
    executor._kv_cache_capacity = executor._read_kv_cache_capacity()
    executor._kv_load_tracker = KvLoadTracker(kv_cache_manager, rank=0, enabled=True)
    return executor


@pytest.mark.parametrize("streaming_events", [False, True])
def test_get_kv_cache_capacity_from_stats(streaming_events):
    """KV capacity is available without consuming iteration stats."""
    kv_stats = Mock()
    kv_stats.max_num_blocks = 123
    kv_stats.tokens_per_block = 64

    kv_cache_manager = Mock()
    kv_cache_manager.get_kv_cache_stats.return_value = kv_stats
    kv_cache_manager.streaming_kv_events_enabled = streaming_events

    executor = _make_executor_with_kv_cache_manager(kv_cache_manager)

    expected = {
        "maxNumBlocks": 123,
        "tokensPerBlock": 64,
        "maxNumTokens": 7872,
    }
    if streaming_events:
        expected["kvEventsEnabled"] = True
    assert executor.get_kv_cache_capacity() == expected


def test_get_kv_cache_capacity_falls_back_to_manager_pool_size():
    """KVCacheManagerV2 exposes capacity through pool attributes."""
    kv_stats = Mock()
    kv_stats.max_num_blocks = 0
    kv_stats.tokens_per_block = 0

    kv_cache_manager = Mock()
    kv_cache_manager.get_kv_cache_stats.return_value = kv_stats
    kv_cache_manager.get_max_resource_count.return_value = 0
    kv_cache_manager.blocks_in_primary_pool = 256
    kv_cache_manager.tokens_per_block = 32

    executor = _make_executor_with_kv_cache_manager(kv_cache_manager)

    assert executor.get_kv_cache_capacity() == {
        "maxNumBlocks": 256,
        "tokensPerBlock": 32,
        "maxNumTokens": 8192,
    }


def test_get_kv_cache_capacity_falls_back_to_max_resource_count():
    kv_stats = Mock()
    kv_stats.max_num_blocks = 0
    kv_stats.tokens_per_block = 0

    kv_cache_manager = Mock()
    kv_cache_manager.get_kv_cache_stats.return_value = kv_stats
    kv_cache_manager.blocks_in_primary_pool = 0
    kv_cache_manager.get_max_resource_count.return_value = 512
    kv_cache_manager.tokens_per_block = 16

    executor = _make_executor_with_kv_cache_manager(kv_cache_manager)

    assert executor.get_kv_cache_capacity() == {
        "maxNumBlocks": 512,
        "tokensPerBlock": 16,
        "maxNumTokens": 8192,
    }


def test_get_kv_cache_load_is_non_destructive_and_rate_limited():
    kv_stats = Mock(max_num_blocks=100, used_num_blocks=25, tokens_per_block=32)
    kv_cache_manager = Mock()
    kv_cache_manager.get_kv_cache_stats.return_value = kv_stats
    executor = _make_executor_with_kv_cache_manager(kv_cache_manager)
    kv_cache_manager.reset_mock()

    executor._kv_load_tracker.record_local(
        executor._kv_load_tracker.sample(executor._kv_cache_capacity)
    )
    first = executor.get_kv_cache_load()
    second = executor.get_kv_cache_load()

    assert first["usedKvBlocks"] == 25
    assert first["totalKvBlocks"] == 100
    assert first["ranks"][0]["rank"] == 0
    assert second == first
    kv_cache_manager.get_kv_cache_stats.assert_called_once()


def test_idle_entry_refreshes_load_before_waiting():
    """A short final request must not leave occupied blocks published forever."""
    kv_stats = types.SimpleNamespace(max_num_blocks=100, used_num_blocks=25, tokens_per_block=32)
    manager = Mock()
    manager.get_kv_cache_stats.return_value = kv_stats
    executor = _make_executor_with_kv_cache_manager(manager)
    executor._kv_load_tracker.idle_sampled = False
    executor._kv_load_tracker.record_local(
        executor._kv_load_tracker.sample(executor._kv_cache_capacity)
    )
    kv_stats.used_num_blocks = 0

    class ReachedIdleWait(Exception):
        pass

    def idle_wait(waiting_queue, num_active, **kwargs):
        assert num_active == 0
        assert executor.get_kv_cache_load()["usedKvBlocks"] == 0
        raise ReachedIdleWait

    executor._fetch_and_enqueue_requests = idle_wait
    with pytest.raises(ReachedIdleWait):
        executor._fetch_new_requests(FCFSWaitingQueue(), [])


def test_capacity_and_load_use_the_same_pool_group_units():
    class Manager:
        tokens_per_block = 32
        capacity_tokens_per_block = 128
        blocks_in_primary_pool = 100

        def get_primary_block_counts(self):
            return 150, 200

    executor = _make_executor_with_kv_cache_manager(Manager())
    executor._kv_load_tracker.record_local(
        executor._kv_load_tracker.sample(executor._kv_cache_capacity)
    )
    assert executor.get_kv_cache_capacity() == {
        "maxNumBlocks": 200,
        "tokensPerBlock": 128,
        "maxNumTokens": 25600,
    }
    assert executor.get_kv_cache_load()["totalKvBlocks"] == 200
    assert executor.get_kv_cache_load()["usedKvBlocks"] == 150


def test_kv_pool_rebalance_refreshes_capacity_without_mixing_discovery_metadata():
    class Manager:
        tokens_per_block = 32
        capacity_tokens_per_block = tokens_per_block

        def __init__(self):
            self.total_blocks = 100
            self.impl = Mock()
            self.impl.adjust.side_effect = lambda: setattr(self, "total_blocks", 80)

        def get_primary_block_counts(self):
            return 0, self.total_blocks

    manager = Manager()
    executor = _make_executor_with_kv_cache_manager(manager)
    executor.kv_cache_manager = manager
    executor.active_requests = []
    executor._suspend_padding_dummies_for_rebalance = Mock(return_value=[])
    executor._resume_padding_dummies_after_rebalance = Mock()
    executor._openengine_discovery = {"node": {"engine_id": "test"}}

    executor._rebalance_kv_pools_now()

    assert executor.get_kv_cache_capacity() == {
        "maxNumBlocks": 80,
        "tokensPerBlock": 32,
        "maxNumTokens": 2560,
    }
    assert executor.get_openengine_discovery() == {"node": {"engine_id": "test"}}


def test_adp_running_counts_update_without_a_new_block_sample():
    """The final request count must update even inside the sampling interval."""
    from tensorrt_llm._torch.pyexecutor.scheduler.rank_state import RankIterStatsPayload, RankState

    manager = Mock()
    manager.get_kv_cache_stats.return_value = types.SimpleNamespace(
        max_num_blocks=100, used_num_blocks=0, tokens_per_block=32
    )
    executor = _make_executor_with_kv_cache_manager(manager)
    executor.enable_attention_dp = True
    executor.enable_iter_perf_stats = False
    executor._kv_load_tracker.idle_sampled = True
    executor.dist = types.SimpleNamespace(rank=0, tp_rank=0)
    states = [
        RankState(
            rank=rank,
            num_active_requests=1,
            iter_stats=RankIterStatsPayload(
                kv_used_blocks=0, kv_total_blocks=100, kv_load_timestamp_ns=123
            ),
        )
        for rank in range(2)
    ]
    executor.adp_router = Mock()
    executor.adp_router.gather_all_rank_states.return_value = states

    class ReachedWait(Exception):
        pass

    def stop_at_wait(*args, **kwargs):
        raise ReachedWait

    executor._fetch_and_enqueue_requests = stop_at_wait
    for running in (1, 0):
        for state in states:
            state.num_active_requests = running
        with pytest.raises(ReachedWait):
            executor._fetch_new_requests(FCFSWaitingQueue(), [])
        assert [rank["runningRequests"] for rank in executor.get_kv_cache_load()["ranks"]] == [
            running,
            running,
        ]


def _classify_termination(
    request, enable_partial_reuse_for_disagg, is_vswa, is_kv_manager_v2, pp_size=1
):
    """Reproduce the termination logic from _handle_responses (py_executor.py).

    Mirrors ``force_terminate_for_partial_reuse = force_terminate_ctx_for_partial_reuse``:
    the early-termination path is enabled only for partial-reuse disagg on the
    V1 KVCacheManager at PP=1. It is disabled for VSWA, KVCacheManagerV2 (no
    store_blocks_for_reuse equivalent), and PP>1 — where termination is routed
    through the DisaggPPTerminationHandler ring consensus via the
    transfer-complete path. (Eager block store stays enabled for PP>1, but it
    is a separate, rank-local concern that does not affect this branch.)

    Returns:
        "terminate" | "stats_only" | "skip"
    """
    force_terminate_for_partial_reuse = (
        enable_partial_reuse_for_disagg and not is_vswa and not is_kv_manager_v2 and pp_size == 1
    )
    if request.is_disagg_context_complete_state:
        return "stats_only"
    elif force_terminate_for_partial_reuse:
        return "terminate"
    elif not request.is_disagg_context_transmission_state:
        return "terminate"
    return "skip"


def _make_request(complete_state, transmission_state):
    req = Mock()
    req.is_disagg_context_complete_state = complete_state
    req.is_disagg_context_transmission_state = transmission_state
    return req


def _make_transfer_coordinator(
    *,
    active_requests=None,
    canceled_request_ids=(),
    tp_size: int = 1,
):
    """Coordinator over mocked services; returns (coordinator, transceiver, effects)."""
    transceiver = Mock()
    transceiver.kv_transfer_timeout_ms = None
    transceiver.supports_inflight_request_cancellation.return_value = False
    transceiver.check_gen_transfer_status.return_value = GenTransferStatus([], [], [])
    effects = Mock(spec=ExecutorEffects)
    active = active_requests if active_requests is not None else []
    coordinator = DisaggTransferCoordinator(
        transceiver=transceiver,
        transfer_manager=Mock(),
        kv_cache_manager=None,
        dist=Mock(rank=0, tp_size=tp_size, world_size=tp_size),
        effects=effects,
        registry=types.SimpleNamespace(
            active_requests=lambda: tuple(active),
            contains=lambda request: request in active,
            remove=active.remove,
            canceled_request_ids=lambda: list(canceled_request_ids),
        ),
        enable_attention_dp=False,
    )
    return coordinator, transceiver, effects


class TestDisaggTerminationGuard:
    """Verify _handle_responses does not double-terminate DISAGG_CONTEXT_COMPLETE
    requests that were already cleaned up by the coordinator's context reap
    (nvbug/5961736)."""

    def test_normal_path_skips_context_complete(self):
        """Without partial reuse, CONTEXT_COMPLETE goes to stats only."""
        req = _make_request(complete_state=True, transmission_state=False)
        assert _classify_termination(req, False, False, False) == "stats_only"

    def test_normal_path_skips_transmission_in_progress(self):
        """Without partial reuse, TRANS_IN_PROGRESS is skipped (still in flight)."""
        req = _make_request(complete_state=False, transmission_state=True)
        assert _classify_termination(req, False, False, False) == "skip"

    def test_normal_path_terminates_regular_request(self):
        """Without partial reuse, a normal finished request is terminated."""
        req = _make_request(complete_state=False, transmission_state=False)
        assert _classify_termination(req, False, False, False) == "terminate"

    def test_partial_reuse_terminates_non_complete(self):
        """With partial reuse, non-CONTEXT_COMPLETE requests are terminated."""
        for complete, transmission in [(False, True), (False, False)]:
            req = _make_request(complete, transmission)
            assert _classify_termination(req, True, False, False) == "terminate"

    def test_partial_reuse_early_terminate_is_pp1_only(self):
        """Early termination of an in-transmission ctx request is a PP=1-only
        optimization. Under PP>1 it is skipped here and terminated later via
        the transfer-complete path (ring consensus); eager store still applies."""
        req = _make_request(complete_state=False, transmission_state=True)
        assert _classify_termination(req, True, False, False, pp_size=1) == "terminate"
        req = _make_request(complete_state=False, transmission_state=True)
        assert _classify_termination(req, True, False, False, pp_size=4) == "skip"

    def test_partial_reuse_skips_context_complete(self):
        """With partial reuse, CONTEXT_COMPLETE still goes to stats only."""
        req = _make_request(complete_state=True, transmission_state=False)
        assert _classify_termination(req, True, False, False) == "stats_only"

    def test_partial_reuse_disabled_by_vswa(self):
        """VSWA disables partial reuse path, falling back to normal logic."""
        req = _make_request(complete_state=False, transmission_state=True)
        assert _classify_termination(req, True, True, False) == "skip"

    def test_partial_reuse_disabled_by_kv_manager_v2(self):
        """KVCacheManagerV2 disables the eager-store path (no
        store_blocks_for_reuse), falling back to normal logic."""
        req = _make_request(complete_state=False, transmission_state=True)
        assert _classify_termination(req, True, False, True) == "skip"

    def test_pp_gt_1_terminates_on_transfer_complete(self):
        """PP>1: the early path leaves the request out of requests_to_terminate
        AND out of new_active_requests, so it is removed from active_requests
        but retained by AsyncTransferManager. The coordinator's release must
        then terminate it exactly once when the transfer completes
        (release_transfer terminates the departed request regardless of the
        flag)."""
        req = Mock()
        coordinator, _, effects = _make_transfer_coordinator(
            active_requests=[],  # already removed by _handle_responses
        )
        coordinator._transfers.end_transfer.return_value = True

        coordinator.release_transfer(req)

        effects.terminate_request.assert_called_once_with(req)

    def test_pp1_retries_deferred_termination_on_transfer_complete(self):
        """The early path cannot free KV while a transfer owns it. Once the
        final claim is released, the departed request must be terminated even
        when the PP=1 early-termination optimization was requested."""
        req = Mock()
        coordinator, _, effects = _make_transfer_coordinator(
            active_requests=[],  # early termination deferred until transfer release
        )
        coordinator._transfers.end_transfer.return_value = True

        coordinator.release_transfer(req)

        effects.terminate_request.assert_called_once_with(req)


# ---------------------------------------------------------------------------
# Tests for _compute_scheduled_tokens with KV cache reuse chunk-shift logic
# ---------------------------------------------------------------------------


def _make_ctx_request(
    context_chunk_size,
    context_remaining_length,
    estimated_reusable_tokens=0,
    is_first_context_chunk=True,
    context_current_position=0,
):
    """Helper to create a mock context request for token computation tests."""
    req = Mock()
    req.context_chunk_size = context_chunk_size
    req.context_remaining_length = context_remaining_length
    req.estimated_reusable_tokens = estimated_reusable_tokens
    req.is_first_context_chunk = is_first_context_chunk
    req.context_current_position = context_current_position
    return req


def _make_gen_request(num_draft_tokens=0):
    """Helper to create a mock generation request."""
    req = Mock()
    req.num_draft_tokens = num_draft_tokens
    return req


def _make_disagg_transfer_request(
    request_id, prompt_len, in_progress=False, total_input_len_cp=None
):
    """Helper to create a mock disaggregated generation transfer request."""
    req = Mock()
    req.request_id = request_id
    req.py_request_id = request_id
    req.py_prompt_len = prompt_len
    req.total_input_len_cp = prompt_len if total_input_len_cp is None else total_input_len_cp
    req.is_disagg_generation_transmission_in_progress = in_progress
    req.is_disagg_generation_transmission_complete = False
    return req


@pytest.fixture
def _clear_disagg_transfer_mode_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY", raising=False)
    monkeypatch.delenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", raising=False)


@pytest.mark.usefixtures("_clear_disagg_transfer_mode_env")
class TestDisaggTransferAdmissionController:
    def test_disabled_preserves_candidates(self):
        controller = DisaggTransferAdmissionController(
            max_tokens_in_buffer=None, tokens_per_block=32
        )
        candidate = _make_disagg_transfer_request(1, 64)

        result = controller.select(active_requests=[], candidates=[candidate])

        assert result.admitted_requests == [candidate]
        assert result.deferred_request_count == 0
        assert not result.is_blocked_by_active_transfers()

    def test_fcfs_budget_counts_active_transfers(self):
        controller = DisaggTransferAdmissionController(max_tokens_in_buffer=64, tokens_per_block=32)
        active = _make_disagg_transfer_request(1, 32, in_progress=True)
        admitted = _make_disagg_transfer_request(2, 32)
        deferred = _make_disagg_transfer_request(3, 32)

        result = controller.select(active_requests=[active], candidates=[admitted, deferred])

        assert result.admitted_requests == [admitted]
        assert result.active_transfer_blocks == 1
        assert result.admitted_transfer_blocks == 1
        assert result.deferred_request_count == 1
        assert result.limited_by_budget
        assert not result.is_blocked_by_active_transfers()

    def test_reports_active_transfer_budget_block(self):
        controller = DisaggTransferAdmissionController(max_tokens_in_buffer=32, tokens_per_block=32)
        active = _make_disagg_transfer_request(1, 32, in_progress=True)
        candidate = _make_disagg_transfer_request(2, 32)

        result = controller.select(active_requests=[active], candidates=[candidate])

        assert result.admitted_requests == []
        assert result.active_transfer_blocks == 1
        assert result.deferred_request_count == 1
        assert result.is_blocked_by_active_transfers()

    def test_admits_oversized_head_when_idle(self):
        controller = DisaggTransferAdmissionController(max_tokens_in_buffer=32, tokens_per_block=32)
        oversized = _make_disagg_transfer_request(1, 96)
        deferred = _make_disagg_transfer_request(2, 32)

        result = controller.select(active_requests=[], candidates=[oversized, deferred])

        assert result.admitted_requests == [oversized]
        assert result.admitted_transfer_blocks == 3
        assert result.deferred_request_count == 1
        assert result.limited_by_budget
        assert not result.is_blocked_by_active_transfers()

    def test_uses_global_cp_prompt_length_for_transfer_cost(self):
        controller = DisaggTransferAdmissionController(
            max_tokens_in_buffer=128, tokens_per_block=32
        )
        request = _make_disagg_transfer_request(1, 32, total_input_len_cp=96)

        result = controller.select(active_requests=[], candidates=[request])

        assert result.admitted_requests == [request]
        assert result.admitted_transfer_blocks == 3


@pytest.mark.usefixtures("_clear_disagg_transfer_mode_env")
class TestDisaggTransferIdleProgress:
    def test_gen_transfer_status_polls_active_transfers(self):
        coordinator, transceiver, _ = _make_transfer_coordinator(
            active_requests=[_make_disagg_transfer_request(1, 32, in_progress=True)]
        )

        coordinator.poll_gen_transfers()

        transceiver.check_gen_transfer_status.assert_called_once_with(0)

    def test_gen_transfer_status_enters_without_local_active_transfers(self):
        """The status poll is a rank consensus; a rank with nothing in flight
        must still enter it."""
        coordinator, transceiver, _ = _make_transfer_coordinator(active_requests=[])

        coordinator.poll_gen_transfers()

        transceiver.check_gen_transfer_status.assert_called_once_with(0)

    def test_gen_transfer_status_skips_sync_mode(self, monkeypatch):
        monkeypatch.setenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", "1")
        coordinator, transceiver, _ = _make_transfer_coordinator()

        coordinator.poll_gen_transfers()

        transceiver.check_gen_transfer_status.assert_not_called()


class TestIdleDisaggLoopPacing:
    """Pacing must cost nothing unless a KV transfer is what holds the loop back."""

    @staticmethod
    def _make_request(*, init_state: bool = False, transfer_in_progress: bool = False) -> Mock:
        req = Mock()
        req.is_disagg_generation_init_state = init_state
        req.is_disagg_generation_transmission_in_progress = transfer_in_progress
        return req

    @pytest.mark.parametrize(
        "has_transceiver, ctx_inflight, request_kwargs, expect_sleep",
        [
            pytest.param(False, True, {"init_state": True}, False, id="not_disagg"),
            pytest.param(True, False, {}, False, id="nothing_pending"),
            pytest.param(True, True, {}, True, id="context_send_inflight"),
            pytest.param(True, False, {"init_state": True}, True, id="gen_awaiting_transfer"),
            pytest.param(
                True, False, {"transfer_in_progress": True}, True, id="gen_receive_inflight"
            ),
        ],
    )
    def test_paces_only_when_a_transfer_can_unblock_the_loop(
        self,
        monkeypatch: pytest.MonkeyPatch,
        has_transceiver: bool,
        ctx_inflight: bool,
        request_kwargs: dict,
        expect_sleep: bool,
    ) -> None:
        sleep = Mock()
        monkeypatch.setattr(
            "tensorrt_llm._torch.disaggregation.orchestration.coordinator.time.sleep", sleep
        )
        executor = object.__new__(PyExecutor)
        executor.kv_connector_manager = None
        executor.dense_dwdp_manager = None
        executor.kv_cache_transceiver = Mock() if has_transceiver else None
        executor.async_transfer_manager = Mock()
        executor.async_transfer_manager.has_any_inflight_requests.return_value = ctx_inflight
        executor.active_requests = [self._make_request(**request_kwargs)]

        executor.disagg.pace_idle()

        assert sleep.called is expect_sleep


class TestDeferUnreadyGenReceivesGate:
    """The coordinator defers unready receives only where the admission fence
    can still be queued behind an in-flight forward and nothing else orders
    the receive after it."""

    @staticmethod
    def _build(*, kv_manager_v2: bool, overlap: bool, pp_size: int, kv_connector: bool):
        executor = object.__new__(PyExecutor)
        executor.dense_dwdp_manager = None
        executor.kv_cache_transceiver = Mock()
        executor._is_kv_manager_v2 = kv_manager_v2
        executor.disable_overlap_scheduler = not overlap
        executor.dist = Mock(rank=0, tp_size=1, world_size=pp_size, pp_size=pp_size)
        executor.kv_connector_manager = Mock() if kv_connector else None
        return executor._build_disagg_coordinator()

    @pytest.mark.parametrize("kv_connector", [False, True], ids=["no_connector", "connector"])
    @pytest.mark.parametrize("pp_size", [1, 2], ids=["pp1", "pp2"])
    @pytest.mark.parametrize("overlap", [True, False], ids=["overlap", "no_overlap"])
    @pytest.mark.parametrize("kv_manager_v2", [True, False], ids=["v2", "v1"])
    def test_defers_only_with_v2_overlap_pp1_and_no_connector(
        self, kv_manager_v2: bool, overlap: bool, pp_size: int, kv_connector: bool
    ) -> None:
        coordinator = self._build(
            kv_manager_v2=kv_manager_v2, overlap=overlap, pp_size=pp_size, kv_connector=kv_connector
        )

        assert isinstance(coordinator, DisaggTransferCoordinator)
        expected = kv_manager_v2 and overlap and pp_size == 1 and not kv_connector
        assert coordinator._defer_unready_gen_receives is expected

    def test_unset_executor_attributes_keep_the_blocking_fence(self) -> None:
        """An executor assembled without the scheduler and cache-manager
        attributes falls back to the blocking fence."""
        executor = object.__new__(PyExecutor)
        executor.kv_cache_transceiver = Mock()

        assert executor._build_disagg_coordinator()._defer_unready_gen_receives is False


class TestDisaggTransferAdmissionPP:
    def test_pp_schedule_serializes_the_admission_decision(self) -> None:
        """Rank 0 admits right after scheduling; the admitted subset and the
        backpressure flag are what it serializes for the other ranks."""
        executor = object.__new__(PyExecutor)
        executor.kv_connector_manager = None
        executor.dense_dwdp_manager = None
        executor.dist = Mock(
            rank=0, is_first_pp_rank=True, is_last_pp_rank=True, tp_size=1, cp_size=1
        )
        executor.enable_attention_dp = False
        executor._disagg_coordinator = Mock()
        executor._disagg_coordinator.admit.return_value = ([], True)
        scheduled_batch = ScheduledRequests()
        candidate = _make_disagg_transfer_request(2, 32)
        executor._schedule = Mock(return_value=(scheduled_batch, [candidate], 0))

        scheduled, fitting, num_fitting, wait_for_progress = PyExecutor._pp_schedule_and_propagate(
            executor,
            microbatch_id=0,
        )

        executor._disagg_coordinator.admit.assert_called_once_with([candidate])
        assert scheduled is scheduled_batch
        assert fitting == []
        assert num_fitting == 0
        assert wait_for_progress

    def test_pp_schedule_propagates_the_admission_decision_to_the_next_rank(self) -> None:
        executor = object.__new__(PyExecutor)
        executor.kv_connector_manager = None
        executor.dense_dwdp_manager = None
        executor.dist = Mock(
            rank=0,
            is_first_pp_rank=True,
            is_last_pp_rank=False,
            tp_size=1,
            cp_size=1,
            pp_size=2,
            next_pp_rank=1,
        )
        executor.enable_attention_dp = False
        executor.send_schedule_handles = [None]
        executor.wait_on_pp_send_handles = Mock()
        executor._disagg_coordinator = Mock()
        executor._disagg_coordinator.admit.return_value = ([], True)
        scheduled_batch = ScheduledRequests()
        candidate = _make_disagg_transfer_request(2, 32)
        executor._schedule = Mock(return_value=(scheduled_batch, [candidate], 0))

        scheduled, fitting, num_fitting, wait_for_progress = PyExecutor._pp_schedule_and_propagate(
            executor,
            microbatch_id=0,
        )

        assert scheduled is scheduled_batch
        assert fitting == []
        assert num_fitting == 0
        assert wait_for_progress
        executor.wait_on_pp_send_handles.assert_called_once()
        wait_args = executor.wait_on_pp_send_handles.call_args.args
        assert wait_args[0] is executor.send_schedule_handles
        assert wait_args[1] == 0
        # The serialized schedule must carry the admission decision itself.
        executor.dist.isend_object.assert_called_once()
        sent, target, _ = executor.dist.isend_object.call_args.args
        assert target == 1
        assert isinstance(sent, SerializableSchedulerOutput)
        assert sent.fitting_disagg_gen_init_requests == []
        assert sent.wait_for_disagg_gen_transfer_progress is True

    def test_pp_schedule_restores_propagated_gate_decision(self):
        executor = object.__new__(PyExecutor)
        executor.kv_connector_manager = None
        executor.dense_dwdp_manager = None
        executor.dist = Mock(
            rank=1,
            is_first_pp_rank=False,
            is_last_pp_rank=True,
            prev_pp_rank=0,
            tp_size=1,
            cp_size=1,
        )
        executor.enable_attention_dp = False
        executor.active_requests = [
            _make_disagg_transfer_request(1, 32, in_progress=True),
            _make_disagg_transfer_request(2, 32),
        ]
        serializable_schedule = SerializableSchedulerOutput(
            encoder_requests=[],
            context_requests_chunking=[],
            context_requests_last_chunk=[],
            generation_requests=[],
            paused_requests=[],
            fitting_disagg_gen_init_requests=[2],
            num_fitting_requests=0,
            wait_for_disagg_gen_transfer_progress=True,
        )
        executor.dist.recv_object = Mock(return_value=serializable_schedule)

        _, fitting, _, wait_for_progress = PyExecutor._pp_schedule_and_propagate(
            executor,
            microbatch_id=0,
        )

        assert [req.py_request_id for req in fitting] == [2]
        assert wait_for_progress


def _snapshot_point_manager(
    manager_kind: str, calls: list[tuple]
) -> Mock | KVCacheManager | KVCacheManagerV2 | None:
    """A recording stand-in, no manager, or a plain V1 or V2 manager."""
    if manager_kind == "hook":
        manager = Mock()
        manager.prepare_expect_snapshot_points.side_effect = lambda requests: calls.append(
            ("prepare", requests)
        )
        return manager
    manager_cls = {"none": None, "v1": KVCacheManager, "v2": KVCacheManagerV2}[manager_kind]
    return None if manager_cls is None else object.__new__(manager_cls)


def _expected_schedule_calls(executor: PyExecutor, manager_kind: str) -> list[tuple]:
    prepare = [("prepare", executor.active_requests)] if manager_kind == "hook" else []
    return prepare + [("schedule", executor.active_requests, executor.inflight_req_ids)]


@pytest.mark.parametrize("manager_kind", ["hook", "none", "v1", "v2"])
def test_nonzero_pp_rank_prepares_snapshot_points_before_local_schedule(
    monkeypatch: pytest.MonkeyPatch,
    manager_kind: str,
) -> None:
    class StopLocalSchedule(RuntimeError):
        pass

    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor.dense_dwdp_manager = None
    executor._is_kv_manager_v2 = False
    executor.dist = Mock(pp_rank=1, rank=1, is_first_pp_rank=False)
    executor.device_id = 0
    profiler = MagicMock()
    profiler.__enter__.return_value = Mock()
    executor._profiler = Mock(return_value=profiler)
    executor.hang_detector = MagicMock()
    executor.enable_iter_perf_stats = False
    executor._fetch_and_activate_new_requests = Mock(return_value=[])
    executor.is_shutdown = False
    executor._handle_control_request = Mock()
    executor.kv_cache_transceiver = None
    executor._pad_attention_dp_dummy_request = Mock()
    scheduled_batch = Mock()
    executor._pp_schedule_and_propagate = Mock(return_value=(scheduled_batch, [], 0, False))
    executor._pp_retry_until_can_schedule = Mock()
    request = Mock()
    executor.active_requests = [request]
    executor.inflight_req_ids = set()
    calls = []
    executor.kv_cache_manager = _snapshot_point_manager(manager_kind, calls)
    request.expect_snapshot_points = [13]
    executor.scheduler = Mock()

    def stop_after_schedule(requests, inflight_req_ids):
        calls.append(("schedule", requests, inflight_req_ids))
        raise StopLocalSchedule

    executor.scheduler.schedule_request.side_effect = stop_after_schedule

    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.py_executor.torch.cuda.set_device", Mock())
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.py_executor.cudart.cudaSetDevice", Mock())
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.py_executor.CUASSERT", Mock())

    with pytest.raises(StopLocalSchedule):
        PyExecutor._executor_loop_pp(executor)

    assert calls == _expected_schedule_calls(executor, manager_kind)
    assert request.expect_snapshot_points == [13]


@pytest.mark.parametrize(
    ("rank", "is_first_pp_rank", "enable_attention_dp", "schedules_batch"),
    [
        (0, True, False, True),
        # A TP rank receives the batch rank 0 scheduled.
        (1, True, False, False),
        # Each first-stage rank of an attention-DP group schedules its own batch.
        (1, True, True, True),
        # A later stage receives the batch of the stage before it.
        (3, False, True, False),
    ],
    ids=["rank0", "tp-first-stage", "adp-first-stage", "adp-later-stage"],
)
def test_each_pp_rank_schedules_once_per_iteration(
    monkeypatch, rank, is_first_pp_rank, enable_attention_dp, schedules_batch
):
    """Scheduler state that advances per pass, such as a prefix wait's budget,
    must advance in step on every PP rank. A rank that scheduled the batch
    itself must not run its scheduler again; every other rank runs it once."""

    class StopAfterSchedule(RuntimeError):
        pass

    executor = object.__new__(PyExecutor)
    executor._reset_scheduler_failure_state()
    executor.kv_connector_manager = None
    executor.dense_dwdp_manager = None
    executor._is_kv_manager_v2 = True
    executor._pp_rebalance_drain_iters = None
    executor._can_pause_for_rebalance = Mock(return_value=False)
    executor.enable_attention_dp = enable_attention_dp
    executor.dist = Mock(rank=rank, pp_rank=rank // 2, tp_size=2, is_first_pp_rank=is_first_pp_rank)
    executor.device_id = 0
    profiler = MagicMock()
    profiler.__enter__.return_value = Mock()
    executor._profiler = Mock(return_value=profiler)
    executor.hang_detector = MagicMock()
    executor.enable_iter_perf_stats = False
    executor._fetch_and_activate_new_requests = Mock(return_value=[])
    executor.is_shutdown = False
    executor._handle_control_request = Mock()
    executor.kv_cache_transceiver = None
    executor._pad_attention_dp_dummy_request = Mock()
    executor._pp_retry_until_can_schedule = Mock()
    executor._mm_encoder_item_scheduling_enabled = False
    executor._terminate_recompute_paused_requests = Mock(side_effect=StopAfterSchedule)
    executor.active_requests = [Mock()]
    executor.inflight_req_ids = set()
    executor.kv_cache_manager = Mock()
    executor.scheduler = Mock()
    executor.scheduler.schedule_request.return_value = types.SimpleNamespace(
        failed_requests=[], fitting_disagg_gen_init_requests=[]
    )

    def schedule_and_propagate(microbatch_id):
        if executor._pp_rank_schedules():
            # PyExecutor._schedule runs the scheduler.
            executor.scheduler.schedule_request(executor.active_requests, executor.inflight_req_ids)
        return ScheduledRequests(), [], 0, False

    executor._pp_schedule_and_propagate = schedule_and_propagate

    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.py_executor.torch.cuda.set_device", Mock())
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.py_executor.cudart.cudaSetDevice", Mock())
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.py_executor.CUASSERT", Mock())

    with pytest.raises(StopAfterSchedule):
        PyExecutor._executor_loop_pp(executor)

    assert executor._pp_rank_schedules() is schedules_batch
    executor.scheduler.schedule_request.assert_called_once()
    assert executor._pp_retry_until_can_schedule.called is not schedules_batch


def test_nonzero_pp_rank_reconciles_local_only_disagg_allocations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StopAfterReconciliation(RuntimeError):
        pass

    executor = object.__new__(PyExecutor)
    executor._reset_scheduler_failure_state()
    executor.kv_connector_manager = None
    executor.dense_dwdp_manager = None
    executor.enable_attention_dp = False
    executor.dist = Mock(
        pp_rank=1, rank=1, tp_size=1, cp_size=1, pp_size=2, world_size=2, is_first_pp_rank=False
    )
    executor.device_id = 0
    profiler = MagicMock()
    profiler.__enter__.return_value = Mock()
    executor._profiler = Mock(return_value=profiler)
    executor.hang_detector = MagicMock()
    executor.enable_iter_perf_stats = False
    executor._is_kv_manager_v2 = True
    executor._pp_rebalance_drain_iters = None
    executor._can_pause_for_rebalance = Mock(return_value=False)
    executor._fetch_and_activate_new_requests = Mock(return_value=[])
    executor.is_shutdown = False
    executor._handle_control_request = Mock()
    executor.kv_cache_transceiver = Mock()
    executor._pad_attention_dp_dummy_request = Mock()
    executor._pp_retry_until_can_schedule = Mock()
    executor._mm_encoder_item_scheduling_enabled = False
    executor._terminate_recompute_paused_requests = Mock()
    executor._pause_recompute_paused_requests = Mock()
    executor._revert_ctx_alloc = Mock()
    executor.inflight_req_ids = set()
    executor.kv_cache_manager = Mock()
    executor.scheduler = Mock()

    canonical = _make_disagg_transfer_request(1, 32)
    local_canonical = _make_disagg_transfer_request(1, 32)
    local_only = _make_disagg_transfer_request(2, 32)
    executor.active_requests = [canonical, local_only]
    scheduled_batch = ScheduledRequests()
    executor._pp_schedule_and_propagate = Mock(
        return_value=(scheduled_batch, [canonical], 0, False)
    )
    executor.scheduler.schedule_request.return_value = types.SimpleNamespace(
        fitting_disagg_gen_init_requests=[local_canonical, local_only], failed_requests=[]
    )
    # Gen-transfer polling and the receive start live in the coordinator, so
    # stub them there. Touch ``executor.disagg`` only after ``_is_kv_manager_v2``
    # is set: the coordinator reads it at construction.
    executor.disagg.poll_gen_transfers = Mock()
    executor.disagg.receive_gen_init = Mock(side_effect=StopAfterReconciliation)

    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor.torch.cuda.set_device",
        Mock(),
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor.cudart.cudaSetDevice",
        Mock(),
    )
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.py_executor.CUASSERT", Mock())

    with pytest.raises(StopAfterReconciliation):
        PyExecutor._executor_loop_pp(executor)

    executor._revert_ctx_alloc.assert_called_once_with([local_only])


@pytest.mark.parametrize("manager_kind", ["hook", "none", "v1", "v2"])
def test_schedule_prepares_snapshot_points_before_scheduling(manager_kind: str) -> None:
    class StopSchedule(RuntimeError):
        pass

    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor.dense_dwdp_manager = None
    request = Mock()
    executor.active_requests = [request]
    executor.inflight_req_ids = set()
    calls = []
    executor.kv_cache_manager = _snapshot_point_manager(manager_kind, calls)
    request.expect_snapshot_points = [13]
    executor.scheduler = Mock()

    def stop_after_schedule(requests, inflight_req_ids):
        calls.append(("schedule", requests, inflight_req_ids))
        raise StopSchedule

    executor.scheduler.schedule_request.side_effect = stop_after_schedule

    with pytest.raises(StopSchedule):
        PyExecutor._schedule(executor)

    assert calls == _expected_schedule_calls(executor, manager_kind)
    assert request.expect_snapshot_points == [13]


@pytest.mark.parametrize("pp_size", [1, 2])
def test_held_transfer_failure_keeps_other_lora_requests_schedulable(pp_size):
    from tensorrt_llm.bindings.internal.batch_manager import ReqIdsSet

    class StopSchedule(RuntimeError):
        pass

    executor = object.__new__(PyExecutor)
    executor.dist = types.SimpleNamespace(pp_size=pp_size)
    executor._is_kv_manager_v2 = True
    held = types.SimpleNamespace(request_id=1, py_request_id=1, lora_task_id=7)
    healthy = types.SimpleNamespace(py_request_id=2, lora_task_id=8)
    executor.active_requests = [held, healthy]
    executor.inflight_req_ids = ReqIdsSet()
    executor.inflight_req_ids.insert(9)
    executor.kv_cache_manager = Mock()
    executor.scheduler = Mock()
    executor.scheduler.schedule_request.side_effect = StopSchedule
    executor._held_transfer_failures()[id(held)] = (held, "transfer failed")

    with pytest.raises(StopSchedule):
        executor._schedule()

    executor.scheduler.schedule_request.assert_called_once()
    requests, inflight = executor.scheduler.schedule_request.call_args.args
    assert requests == ([healthy] if pp_size == 1 else [held, healthy])
    assert inflight is executor.inflight_req_ids
    if pp_size == 1:
        executor.scheduler.set_transfer_held_requests.assert_called_once_with([held])
    else:
        executor.scheduler.set_transfer_held_requests.assert_not_called()
    assert set(executor.inflight_req_ids) == {9}


def _partial_prefill_rank(dist, tp_size, *, write_in_flight):
    """One CTX rank whose pipelined send has an earlier chunk's write submitted."""
    from tensorrt_llm._torch.disaggregation.base.transfer import SessionStatus, WaitResult
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    class PartialSendSession:
        disagg_request_id = 5

        def __init__(self):
            self.status = SessionStatus.READY
            self.write_in_flight = write_in_flight
            self.cancel_calls = 0
            self.closed = False

        def cancel(self):
            self.cancel_calls += 1
            self.status = SessionStatus.CANCELLED

        def has_failed(self):
            return self.status == SessionStatus.CANCELLED

        def is_completed(self):
            return False

        def has_transferring_tasks(self):
            return self.write_in_flight

        def wait_complete(self, blocking=True):
            return WaitResult.FAILED if self.has_failed() else None

        def close(self):
            self.closed = True
            return True

    request = types.SimpleNamespace(
        py_request_id=5,
        request_id=5,
        py_client_id=105,
        py_disaggregated_params=None,
        is_context_only_request=True,
        is_generation_only_request=False,
        state=LlmRequestState.CONTEXT_INIT,
        context_remaining_length=4,
        context_current_position=4,
        py_kv_transfer_timed_out=False,
        py_kv_send_session_retired=False,
    )
    session = PartialSendSession()

    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._send_sessions = {5: session}
    transceiver._send_reqs = {5: request}
    transceiver._recv_sessions = {}
    transceiver._wait_reqs = {}
    transceiver._rank_info_start_failures = None
    transceiver._pending_rank_info_admissions = None
    transceiver._ever_had_send_session = True
    transceiver._dist = dist
    transceiver._ctx_need_tp_sync = tp_size > 1
    transceiver._ctx_need_pp_sync = False
    transceiver._transfer_worker = Mock()

    coordinator = object.__new__(DisaggTransferCoordinator)
    coordinator._transceiver = transceiver
    coordinator._deferred_gen_receives = []
    coordinator._unpublished_gen_receives = {}
    # The partial send is not in the transfer manager; only the reaper retires it.
    coordinator._dist = dist
    coordinator._transfers = Mock()
    coordinator._transfers.has_any_inflight_requests.return_value = False
    coordinator._transfers.requests_in_transfer.return_value = {}
    coordinator._context_cancellation_drains = set()
    coordinator._pending_ctx_transfer_failures = set()
    coordinator._timed_out_ctx_cancelled_ids = set()
    coordinator._released_ctx_send_ids = set()
    coordinator._check_transfer_errors = Mock()

    executor = object.__new__(PyExecutor)
    executor._error_budget = Mock()
    executor._fatal_error = None
    executor.enable_attention_dp = False
    executor.dist = Mock(world_size=tp_size)
    executor._pending_transfer_responses = []
    executor._pending_response_terminations = []
    executor.kv_cache_transceiver = transceiver
    executor._disagg_coordinator = coordinator
    executor.async_transfer_manager = Mock()
    executor.async_transfer_manager.requests_in_transfer.return_value = {}
    responses = []
    executor._enqueue_responses = Mock(side_effect=responses.extend)
    executor._terminate_request = Mock()
    executor._wait_for_model_engine_input_copy = Mock()
    executor.active_requests = [request]
    return types.SimpleNamespace(
        request=request,
        session=session,
        transceiver=transceiver,
        coordinator=coordinator,
        executor=executor,
        responses=responses,
    )


@pytest.mark.parametrize("tp_size", [1, 2])
def test_failed_partial_pipelined_prefill_retires_its_send_session(monkeypatch, tp_size):
    """A forward failure after an earlier pipelined chunk retires that send on every rank.

    The failure is parked, so no later chunk runs and the send never gets its
    last slice, and the generation side never cancels. The send is cancelled
    when the failure is parked. The request is the only one and is excluded
    from scheduling, so only the idle poll of an empty batch drives the reaper.
    On TP2 the first rank's write has already drained while the last rank's is
    in flight: the drained rank keeps its session, so both ranks retire it in
    the same idle pass once the last write drains, and each reports the
    original error exactly once.
    """
    from tensorrt_llm._torch.disaggregation.base.transfer import SessionStatus

    monkeypatch.setenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", "1")
    group = FakeDistGroup(world_size=tp_size, tp_size=tp_size)
    ranks = [
        _partial_prefill_rank(group.rank(rank), tp_size, write_in_flight=rank == tp_size - 1)
        for rank in range(tp_size)
    ]

    def reap_round(rank):
        state = ranks[rank]
        state.coordinator.poll_progress_when_idle(batch_is_empty=True)
        state.executor._sweep_transfer_held_failures()

    for state in ranks:
        state.executor._handle_errors(
            "forward failed", requests=[state.request], charge_budget=False
        )
        # A later error while the write is in flight keeps the original outcome.
        state.executor._handle_errors(
            "transfer failed", requests=[state.request], charge_budget=False
        )

    # Cancelled locally (which notifies the generation side), but a submitted
    # write still reads the pages on one rank: nothing is released or reported.
    for _ in range(5):
        for state in ranks:
            assert state.session.status == SessionStatus.CANCELLED
            assert state.session.cancel_calls == 2
            assert state.transceiver._send_sessions == {5: state.session}
            assert not state.session.closed
            assert state.executor._held_transfer_failures() == {
                id(state.request): (state.request, "forward failed")
            }
            assert state.executor.active_requests == [state.request]
            state.executor._terminate_request.assert_not_called()
            assert state.responses == []
        group.run(reap_round)

    ranks[-1].session.write_in_flight = False
    group.run(reap_round)
    for state in ranks:
        assert state.session.closed
        assert state.transceiver._send_sessions == {}
        assert state.request.py_kv_send_session_retired
        assert state.executor._held_transfer_failures() == {}
        assert state.executor.active_requests == []

    group.run(reap_round)
    for state in ranks:
        state.executor._terminate_request.assert_called_once_with(state.request)
        assert [(req_id, response.error_msg) for req_id, response in state.responses] == [
            (5, "forward failed")
        ]
    collectives = [[name for name, _ in group.rank(rank).calls] for rank in range(tp_size)]
    assert all(names == collectives[0] for names in collectives)
    assert bool(collectives[0]) == (tp_size > 1)


class TestComputeScheduledTokens:
    """Tests for PyExecutor._compute_scheduled_tokens.

    Validates the chunk-shift aware token accounting: setPrepopulatedPromptLen
    shifts the chunk window right by the reused amount rather than shrinking it.
    Non-last chunks cost chunkSize; only last chunks cost remaining - reusable.
    """

    def test_no_reuse(self):
        """Without reuse, compute = chunk_size."""
        ctx = [_make_ctx_request(context_chunk_size=100, context_remaining_length=100)]
        assert PyExecutor._compute_scheduled_tokens(ctx, []) == 100

    def test_last_chunk_with_reuse(self):
        """Last chunk (reusable + chunk >= remaining): compute = chunk - reusable."""
        # promptLen=100, reusable=60, chunk=100 (full context)
        # 60 + 100 >= 100 → last chunk → compute = max(1, 100 - 60) = 40
        ctx = [
            _make_ctx_request(
                context_chunk_size=100, context_remaining_length=100, estimated_reusable_tokens=60
            )
        ]
        assert PyExecutor._compute_scheduled_tokens(ctx, []) == 40

    def test_non_last_chunk_with_reuse(self):
        """Non-last chunk (reusable + chunk < remaining): compute = chunk_size.

        This is the core chunk-shift scenario. The old formula would compute
        max(0, 25 - 30) = 0, but the correct cost is 25 because the chunk
        window shifts right rather than shrinking.
        """
        # promptLen=100, reusable=30, chunk=25
        # 30 + 25 = 55 < 100 → non-last chunk → compute = 25
        ctx = [
            _make_ctx_request(
                context_chunk_size=25, context_remaining_length=100, estimated_reusable_tokens=30
            )
        ]
        assert PyExecutor._compute_scheduled_tokens(ctx, []) == 25

    def test_non_first_chunk_ignores_reuse(self):
        """Reusable tokens only apply to the first context chunk."""
        ctx = [
            _make_ctx_request(
                context_chunk_size=50,
                context_remaining_length=50,
                estimated_reusable_tokens=30,
                is_first_context_chunk=False,
            )
        ]
        assert PyExecutor._compute_scheduled_tokens(ctx, []) == 50

    def test_v2_scheduler_position_advanced(self):
        """V2 scheduler: context_current_position already advanced past reuse.

        reusable_in_chunk = max(0, 30 - 30) = 0 → no credit → compute = chunk.
        """
        ctx = [
            _make_ctx_request(
                context_chunk_size=50,
                context_remaining_length=70,
                estimated_reusable_tokens=30,
                context_current_position=30,
            )
        ]
        assert PyExecutor._compute_scheduled_tokens(ctx, []) == 50

    def test_min_compute_is_one(self):
        """Compute cost is floored at 1 even when reusable >= chunk_size."""
        # chunk=10, remaining=10, reusable=15 → last chunk → max(1, 10-15) = 1
        ctx = [
            _make_ctx_request(
                context_chunk_size=10, context_remaining_length=10, estimated_reusable_tokens=15
            )
        ]
        assert PyExecutor._compute_scheduled_tokens(ctx, []) == 1

    def test_generation_tokens(self):
        """Generation requests contribute 1 + num_draft_tokens each."""
        gen = [_make_gen_request(3), _make_gen_request(0)]
        assert PyExecutor._compute_scheduled_tokens([], gen) == (1 + 3) + (1 + 0)

    def test_mixed_context_and_generation(self):
        """Combined context (with chunk-shift) and generation tokens."""
        # Non-last chunk: compute = 25
        ctx = [
            _make_ctx_request(
                context_chunk_size=25, context_remaining_length=100, estimated_reusable_tokens=30
            )
        ]
        gen = [_make_gen_request(2)]
        # 25 ctx + (1 + 2) gen = 28
        assert PyExecutor._compute_scheduled_tokens(ctx, gen) == 28

    def test_multiple_ctx_requests_mixed_chunks(self):
        """Multiple context requests: one non-last chunk, one last chunk."""
        # req0: non-last chunk → compute = 20
        req0 = _make_ctx_request(
            context_chunk_size=20, context_remaining_length=100, estimated_reusable_tokens=30
        )
        # req1: last chunk (reuse=10, chunk=50, remaining=50) → 10+50>=50
        # → compute = max(1, 50-10) = 40
        req1 = _make_ctx_request(
            context_chunk_size=50, context_remaining_length=50, estimated_reusable_tokens=10
        )
        assert PyExecutor._compute_scheduled_tokens([req0, req1], []) == 20 + 40


def _make_batch_wait_ctx(request_id, chunk=200, remaining=200, first=True):
    """Context request carrying the fields batch waiting and ScheduledRequests read."""
    return types.SimpleNamespace(
        py_request_id=request_id,
        py_batch_wait_iters=0,
        context_chunk_size=chunk,
        context_remaining_length=remaining,
        estimated_reusable_tokens=0,
        is_first_context_chunk=first,
        context_current_position=0,
        is_last_context_chunk=chunk >= remaining,
        py_ced_replay=None,
    )


def _make_batch_wait_gen(request_id, num_draft_tokens=7):
    return types.SimpleNamespace(py_request_id=request_id, num_draft_tokens=num_draft_tokens)


def _make_batch_wait_executor(
    timeout_iters=3, ratio=1.0, max_num_tokens=8128, enable_attention_dp=False
):
    """PyExecutor stub with only the attributes `_schedule` reads."""
    executor = object.__new__(PyExecutor)
    executor.max_num_tokens = max_num_tokens
    executor.batch_wait_timeout_iters = timeout_iters
    executor.batch_wait_max_tokens_ratio = ratio
    executor.enable_batch_waiting = timeout_iters > 0 or ratio > 0
    executor.batch_wait_iters_count = 0
    executor._init_batch_wait_stats()
    executor.is_encoder_decoder = False
    executor.enable_attention_dp = enable_attention_dp
    executor.attention_dp_enable_balance = False
    executor.kv_cache_transceiver = None
    executor.kv_cache_manager = Mock(spec=["prepare_expect_snapshot_points"])
    executor._cap_context_by_total_kv_len = lambda requests: requests
    executor._maybe_record_hang_diagnostic_phase = Mock()
    executor.active_requests = []
    executor.inflight_req_ids = set()
    executor.scheduler = Mock(spec=["schedule_request", "take_lost_kv_requests"])
    executor.scheduler.take_lost_kv_requests.return_value = []
    executor.scheduler.uncharged_park_ids = frozenset()
    executor.global_rank = 0
    return executor


def _schedule_batch_wait(executor, context_requests, generation_requests):
    """Run one `_schedule` pass and return the admitted context requests."""
    executor.scheduler.schedule_request.return_value = SchedulerOutput(
        encoder_requests=[],
        context_requests=list(context_requests),
        generation_requests=list(generation_requests),
        paused_requests=[],
        fitting_disagg_gen_init_requests=[],
        num_fitting_requests=len(context_requests) + len(generation_requests),
    )
    scheduled, _, _ = PyExecutor._schedule(executor)
    assert scheduled.generation_requests == list(generation_requests)
    return scheduled.context_requests


class TestScheduleBatchWaiting:
    """Batch waiting in `_schedule`: per-request hold counts, release and the hold limit."""

    def test_holds_context_while_generation_is_scheduled(self):
        executor = _make_batch_wait_executor(timeout_iters=3)
        ctx, gen = _make_batch_wait_ctx(1), _make_batch_wait_gen(100)

        for expected_count in (1, 2, 3):
            assert _schedule_batch_wait(executor, [ctx], [gen]) == []
            assert ctx.py_batch_wait_iters == expected_count
            assert executor.batch_wait_iter_log == f"batch_wait_hold = {expected_count}, "
        assert executor._batch_wait_stats["held_iters"] == 3
        assert executor._batch_wait_stats["max_hold"] == 3

    def test_releases_at_timeout(self):
        executor = _make_batch_wait_executor(timeout_iters=3)
        ctx, gen = _make_batch_wait_ctx(1), _make_batch_wait_gen(100)
        for _ in range(3):
            _schedule_batch_wait(executor, [ctx], [gen])

        assert _schedule_batch_wait(executor, [ctx], [gen]) == [ctx]
        assert ctx.py_batch_wait_iters == 4
        assert executor.batch_wait_iters_count == 0
        assert executor.batch_wait_iter_log == ""
        assert executor._batch_wait_stats["release_timeout"] == 1

    def test_drained_hold_does_not_shorten_next_hold(self):
        """Regression: a hold that ended because generation drained used to leak its count."""
        executor = _make_batch_wait_executor(timeout_iters=3)
        first, second = _make_batch_wait_ctx(1), _make_batch_wait_ctx(2)
        gen = _make_batch_wait_gen(100)
        for _ in range(2):
            assert _schedule_batch_wait(executor, [first], [gen]) == []

        # Generation drained: no wait check, the held request is admitted.
        assert _schedule_batch_wait(executor, [first], []) == [first]

        for _ in range(3):
            assert _schedule_batch_wait(executor, [second], [gen]) == []
        assert _schedule_batch_wait(executor, [second], [gen]) == [second]
        assert executor._batch_wait_stats["release_drain"] == 1

    def test_admission_without_generation_counts_no_drain(self):
        executor = _make_batch_wait_executor(timeout_iters=3)
        ctx = _make_batch_wait_ctx(1)

        assert _schedule_batch_wait(executor, [ctx], []) == [ctx]
        assert ctx.py_batch_wait_iters == 4
        assert executor._batch_wait_stats["release_drain"] == 0

    def test_disabled_batch_waiting_admits_and_leaves_state(self):
        executor = _make_batch_wait_executor(timeout_iters=0, ratio=0)
        ctx, gen = _make_batch_wait_ctx(1), _make_batch_wait_gen(100)

        assert _schedule_batch_wait(executor, [ctx], [gen]) == [ctx]
        assert ctx.py_batch_wait_iters == 0
        assert executor.batch_wait_iters_count == 0
        assert executor.batch_wait_iter_log == ""

    def test_ratio_without_timeout_never_holds(self):
        executor = _make_batch_wait_executor(timeout_iters=0, ratio=1.0)
        ctx, gen = _make_batch_wait_ctx(1), _make_batch_wait_gen(100)

        assert _schedule_batch_wait(executor, [ctx], [gen]) == [ctx]
        assert executor.batch_wait_iters_count == 0

    def test_timeout_without_ratio_never_holds(self):
        """The token threshold is ratio * max_num_tokens, so ratio 0 releases every batch."""
        executor = _make_batch_wait_executor(timeout_iters=3, ratio=0)
        ctx, gen = _make_batch_wait_ctx(1), _make_batch_wait_gen(100)

        assert _schedule_batch_wait(executor, [ctx], [gen]) == [ctx]

    def test_attention_dp_does_not_hold(self):
        executor = _make_batch_wait_executor(timeout_iters=3, enable_attention_dp=True)
        ctx, gen = _make_batch_wait_ctx(1), _make_batch_wait_gen(100)

        assert _schedule_batch_wait(executor, [ctx], [gen]) == [ctx]
        assert executor.batch_wait_iters_count == 0

    def test_chunk_at_token_threshold_is_admitted(self):
        executor = _make_batch_wait_executor(timeout_iters=3, max_num_tokens=8128)
        small, gen = _make_batch_wait_ctx(1), _make_batch_wait_gen(100)
        assert _schedule_batch_wait(executor, [small], [gen]) == []

        # Fresh request reaching the token threshold alone never waited: release_tokens stays 0.
        large = _make_batch_wait_ctx(2, chunk=8120, remaining=8120)
        assert _schedule_batch_wait(executor, [large], [gen]) == [large]
        assert large.py_batch_wait_iters == 4
        assert executor._batch_wait_stats["release_tokens"] == 0

        # A previously held request admitted when the batch reaches the token threshold counts once.
        filler = _make_batch_wait_ctx(3, chunk=8100, remaining=8100)
        assert _schedule_batch_wait(executor, [small, filler], [gen]) == [small, filler]
        assert small.py_batch_wait_iters == 4
        assert executor._batch_wait_stats["release_tokens"] == 1

        # A previously released peer alongside a held request still counts token release.
        held = _make_batch_wait_ctx(4)
        assert _schedule_batch_wait(executor, [held], [gen]) == []
        assert _schedule_batch_wait(executor, [large, held], [gen]) == [large, held]
        assert executor._batch_wait_stats["release_tokens"] == 2

    def test_chunk_below_token_threshold_is_held(self):
        """A 64-aligned chunk under the generation-reduced budget stays below the threshold."""
        executor = _make_batch_wait_executor(timeout_iters=3, max_num_tokens=8128)
        chunk = _make_batch_wait_ctx(1, chunk=8064, remaining=40000)
        assert _schedule_batch_wait(executor, [chunk], [_make_batch_wait_gen(100)]) == []

    def test_cancelled_hold_does_not_shorten_next_hold(self):
        executor = _make_batch_wait_executor(timeout_iters=3)
        cancelled, later = _make_batch_wait_ctx(1), _make_batch_wait_ctx(2)
        gen = _make_batch_wait_gen(100)
        for _ in range(2):
            _schedule_batch_wait(executor, [cancelled], [gen])

        # The held request is gone; generation-only iterations hold nothing.
        assert _schedule_batch_wait(executor, [], [gen]) == []

        for _ in range(3):
            assert _schedule_batch_wait(executor, [later], [gen]) == []
        assert _schedule_batch_wait(executor, [later], [gen]) == [later]

    def test_deferred_held_request_keeps_its_count(self):
        executor = _make_batch_wait_executor(timeout_iters=3)
        ctx, gen = _make_batch_wait_ctx(1), _make_batch_wait_gen(100)
        for _ in range(2):
            _schedule_batch_wait(executor, [ctx], [gen])

        # The scheduler skips the held request for one pass, then returns it.
        _schedule_batch_wait(executor, [], [gen])
        assert _schedule_batch_wait(executor, [ctx], [gen]) == []
        assert ctx.py_batch_wait_iters == 3
        assert _schedule_batch_wait(executor, [ctx], [gen]) == [ctx]

    def test_new_arrival_is_released_with_the_oldest_held_request(self):
        executor = _make_batch_wait_executor(timeout_iters=3)
        first, second = _make_batch_wait_ctx(1), _make_batch_wait_ctx(2)
        gen = _make_batch_wait_gen(100)
        _schedule_batch_wait(executor, [first], [gen])

        for _ in range(2):
            assert _schedule_batch_wait(executor, [first, second], [gen]) == []
        assert (first.py_batch_wait_iters, second.py_batch_wait_iters) == (3, 2)
        assert _schedule_batch_wait(executor, [first, second], [gen]) == [first, second]
        assert second.py_batch_wait_iters == 4

    def test_continuation_chunk_is_not_held_again(self):
        executor = _make_batch_wait_executor(timeout_iters=3)
        gen = _make_batch_wait_gen(100)
        first_chunk = _make_batch_wait_ctx(1, chunk=4096, remaining=20000)
        for _ in range(3):
            _schedule_batch_wait(executor, [first_chunk], [gen])
        assert _schedule_batch_wait(executor, [first_chunk], [gen]) == [first_chunk]

        continuation = first_chunk
        continuation.is_first_context_chunk = False
        newcomer = _make_batch_wait_ctx(2)
        assert _schedule_batch_wait(executor, [continuation, newcomer], [gen]) == [
            continuation,
            newcomer,
        ]

    def test_request_admitted_without_generation_is_not_held_later(self):
        executor = _make_batch_wait_executor(timeout_iters=3)
        ctx, gen = _make_batch_wait_ctx(1, chunk=4096, remaining=20000), _make_batch_wait_gen(100)
        assert _schedule_batch_wait(executor, [ctx], []) == [ctx]

        ctx.is_first_context_chunk = False
        assert _schedule_batch_wait(executor, [ctx], [gen]) == [ctx]

    def test_request_deferred_by_kv_cap_after_release_is_admitted_next_pass(self):
        """A request released by the wait logic but deferred by a later capacity cap is not held again."""
        executor = _make_batch_wait_executor(timeout_iters=3)
        executor._cap_context_by_total_kv_len = lambda requests: requests[:1]
        first, second = _make_batch_wait_ctx(1), _make_batch_wait_ctx(2)
        gen = _make_batch_wait_gen(100)
        for _ in range(3):
            assert _schedule_batch_wait(executor, [first, second], [gen]) == []

        assert _schedule_batch_wait(executor, [first, second], [gen]) == [first]
        assert _schedule_batch_wait(executor, [second], [gen]) == [second]

    @pytest.mark.parametrize("held_before", [0, 1], ids=["fresh", "held_once"])
    def test_request_deferred_by_kv_cap_without_wait_check_keeps_its_count(self, held_before):
        """Regression: a pass without generation used to release requests the KV cap then deferred.

        The deferred request then ran its first prefill next to the decode of the request admitted
        with it, although the batch stayed below the token threshold.
        """
        timeout_iters = 3
        executor = _make_batch_wait_executor(timeout_iters=timeout_iters)
        executor._cap_context_by_total_kv_len = lambda requests: requests[:1]
        first, second = _make_batch_wait_ctx(1), _make_batch_wait_ctx(2)
        for _ in range(held_before):
            assert _schedule_batch_wait(executor, [second], [_make_batch_wait_gen(100)]) == []

        # No generation scheduled, so no wait check: the KV cap keeps `first` and defers `second`.
        assert _schedule_batch_wait(executor, [first, second], []) == [first]
        assert first.py_batch_wait_iters == timeout_iters + 1
        assert second.py_batch_wait_iters == held_before
        assert executor._batch_wait_stats["release_drain"] == 0

        # `first` decodes now: `second` is held for the rest of its window, then released.
        first_gen = _make_batch_wait_gen(first.py_request_id)
        for expected_count in range(held_before + 1, timeout_iters + 1):
            assert _schedule_batch_wait(executor, [second], [first_gen]) == []
            assert second.py_batch_wait_iters == expected_count
        assert _schedule_batch_wait(executor, [second], [first_gen]) == [second]
        assert executor._batch_wait_stats["release_timeout"] == 1

    def test_alternating_requests_are_each_held_at_most_timeout_iters(self):
        """The scheduler alternating two held requests cannot extend either hold."""
        timeout_iters = 3
        executor = _make_batch_wait_executor(timeout_iters=timeout_iters)
        first, second = _make_batch_wait_ctx(1), _make_batch_wait_ctx(2)
        gen = _make_batch_wait_gen(100)
        held = {first.py_request_id: 0, second.py_request_id: 0}
        admitted = set()

        for _ in range(4 * timeout_iters):
            for ctx in (first, second):
                if ctx.py_request_id in admitted:
                    continue
                if _schedule_batch_wait(executor, [ctx], [gen]) == [ctx]:
                    admitted.add(ctx.py_request_id)
                else:
                    held[ctx.py_request_id] += 1

        assert admitted == {first.py_request_id, second.py_request_id}
        assert held == {first.py_request_id: timeout_iters, second.py_request_id: timeout_iters}

    def test_hold_marker_ignores_capacity_filters(self):
        """A batch released by the wait logic and then emptied by a capacity cap is not a hold."""
        executor = _make_batch_wait_executor(timeout_iters=3)
        ctx, gen = _make_batch_wait_ctx(1), _make_batch_wait_gen(100)
        for _ in range(3):
            _schedule_batch_wait(executor, [ctx], [gen])

        executor._cap_context_by_total_kv_len = lambda requests: []
        assert _schedule_batch_wait(executor, [ctx], [gen]) == []
        assert executor.batch_wait_iter_log == ""
        assert executor._batch_wait_stats["held_iters"] == 3

    def test_stats_logged_at_most_once_a_minute_and_on_flush(self):
        executor = _make_batch_wait_executor(timeout_iters=3)
        ctx, gen = _make_batch_wait_ctx(1), _make_batch_wait_gen(100)
        with patch("tensorrt_llm._torch.pyexecutor.py_executor.logger") as mock_logger:
            executor._batch_wait_stats_logged_at -= 61.0
            _schedule_batch_wait(executor, [ctx], [gen])
            _schedule_batch_wait(executor, [ctx], [gen])
            mock_logger.info.assert_called_once()
            assert "held_iters=1" in mock_logger.info.call_args.args[0]

            executor._maybe_log_batch_wait_stats(force=True)
            assert mock_logger.info.call_count == 2
            assert "held_iters=2" in mock_logger.info.call_args.args[0]

            # Nothing new since the last log: a flush logs nothing.
            executor._maybe_log_batch_wait_stats(force=True)
            assert mock_logger.info.call_count == 2

    def test_drain_at_exact_timeout_limit_counts_once_and_continuation_does_not_recount(self):
        executor = _make_batch_wait_executor(timeout_iters=3)
        ctx, gen = _make_batch_wait_ctx(1, chunk=64, remaining=256), _make_batch_wait_gen(100)
        for _ in range(3):
            assert _schedule_batch_wait(executor, [ctx], [gen]) == []
        assert ctx.py_batch_wait_iters == 3

        assert _schedule_batch_wait(executor, [ctx], []) == [ctx]
        assert ctx.py_batch_wait_iters == 4
        assert executor._batch_wait_stats["release_drain"] == 1

        ctx.is_first_context_chunk = False
        assert _schedule_batch_wait(executor, [ctx], []) == [ctx]
        assert _schedule_batch_wait(executor, [ctx], [gen]) == [ctx]
        assert executor._batch_wait_stats["release_drain"] == 1
        assert executor._batch_wait_stats["release_timeout"] == 0

    def test_continuations_and_unheld_modes_do_not_inflate_release_counters(self):
        # Drain-admitted request followed by mixed continuations records zero releases.
        executor = _make_batch_wait_executor(timeout_iters=3)
        ctx, gen = _make_batch_wait_ctx(1, chunk=64, remaining=256), _make_batch_wait_gen(100)
        assert _schedule_batch_wait(executor, [ctx], []) == [ctx]
        ctx.is_first_context_chunk = False
        for _ in range(3):
            assert _schedule_batch_wait(executor, [ctx], [gen]) == [ctx]
        assert executor._batch_wait_stats == {
            "held_iters": 0,
            "release_timeout": 0,
            "release_drain": 0,
            "release_tokens": 0,
            "max_hold": 0,
        }

        # Ratio-only (timeout=0) and timeout-only (ratio=0) record zero releases.
        for timeout_iters, ratio in ((0, 1.0), (3, 0.0)):
            ex = _make_batch_wait_executor(timeout_iters=timeout_iters, ratio=ratio)
            req = _make_batch_wait_ctx(1)
            assert _schedule_batch_wait(ex, [req], [gen]) == [req]
            assert ex._batch_wait_stats["release_timeout"] == 0
            assert ex._batch_wait_stats["release_tokens"] == 0

    @pytest.mark.parametrize(
        "flag", ["enable_attention_dp", "is_encoder_decoder"], ids=["adp", "encdec"]
    )
    def test_ineligible_modes_do_not_mutate_batch_wait_state(self, flag):
        executor = _make_batch_wait_executor(timeout_iters=3)
        setattr(executor, flag, True)
        ctx, gen = _make_batch_wait_ctx(1), _make_batch_wait_gen(100)
        assert _schedule_batch_wait(executor, [ctx], [gen]) == [ctx]
        assert _schedule_batch_wait(executor, [ctx], []) == [ctx]
        assert ctx.py_batch_wait_iters == 0
        assert executor._batch_wait_stats["release_drain"] == 0

    def test_stats_logged_on_rank_zero_only(self):
        executor = _make_batch_wait_executor(timeout_iters=3)
        executor.global_rank = 1
        ctx, gen = _make_batch_wait_ctx(1), _make_batch_wait_gen(100)
        with patch("tensorrt_llm._torch.pyexecutor.py_executor.logger") as mock_logger:
            _schedule_batch_wait(executor, [ctx], [gen])
            executor._maybe_log_batch_wait_stats(force=True)
        mock_logger.info.assert_not_called()


class TestScheduleUnchargedParks:
    """`_schedule` with uncharged parks, which leave the batch before the forward pass.

    Batch waiting and the context-MLA KV-length cap count only the charged
    chunks. The parks stay in the batch, in order, for `prepare_resources`.
    """

    def test_a_park_does_not_end_a_hold_on_tokens(self):
        executor = _make_batch_wait_executor(timeout_iters=3, ratio=0.5, max_num_tokens=8128)
        park = _make_batch_wait_ctx(1, chunk=8000, remaining=8000)
        charged = _make_batch_wait_ctx(2, chunk=100, remaining=100)
        gen = _make_batch_wait_gen(100)
        executor.scheduler.uncharged_park_ids = frozenset({park.py_request_id})

        # Counted, the park's 8000 tokens would pass the 4064-token threshold.
        assert _schedule_batch_wait(executor, [park, charged], [gen]) == [park]
        assert charged.py_batch_wait_iters == 1
        assert executor.batch_wait_iter_log == "batch_wait_hold = 1, "
        # The executor releases the park without a counter, so no hold waits for it later.
        assert park.py_batch_wait_iters == executor.batch_wait_timeout_iters + 1
        assert executor._batch_wait_stats["release_tokens"] == 0

        # Its load landed: the request comes back charged, and batch waiting does not hold it.
        executor.scheduler.uncharged_park_ids = frozenset()
        park.is_first_context_chunk = False
        park.context_chunk_size = park.context_remaining_length = 100
        assert _schedule_batch_wait(executor, [park, charged], [gen]) == [park, charged]

    def test_parks_beside_generation_hold_nothing(self):
        executor = _make_batch_wait_executor(timeout_iters=3)
        park = _make_batch_wait_ctx(1)
        executor.scheduler.uncharged_park_ids = frozenset({park.py_request_id})

        assert _schedule_batch_wait(executor, [park], [_make_batch_wait_gen(100)]) == [park]
        assert park.py_batch_wait_iters == executor.batch_wait_timeout_iters + 1
        assert executor.batch_wait_iter_log == ""
        assert executor._batch_wait_stats["held_iters"] == 0

    def test_the_kv_length_cap_counts_only_charged_chunks(self):
        """A park's attended KV does not push a charged chunk out; the cap still trims the rest."""
        executor = _make_batch_wait_executor(timeout_iters=0, ratio=0)
        # The real cap, not the stub's identity.
        del executor._cap_context_by_total_kv_len
        executor._get_ctx_mla_kv_len_cap = lambda: 1000
        park = _make_batch_wait_ctx(1, chunk=900, remaining=900)
        first = _make_batch_wait_ctx(2, chunk=600, remaining=600)
        second = _make_batch_wait_ctx(3, chunk=600, remaining=600)
        for req in (park, first, second):
            req.orig_prompt_len = req.context_remaining_length
        executor.scheduler.uncharged_park_ids = frozenset({park.py_request_id})

        assert _schedule_batch_wait(executor, [park, first, second], []) == [park, first]


# ---------------------------------------------------------------------------
# Tests for event-loop crash propagation to _await_single_response callers.
#
# nvbug 6038228: when PyExecutor._event_loop_wrapper crashed (e.g. KV cache
# OOM), the main thread parked in _await_single_response would block forever
# because is_shutdown was never set / observed by the wait predicate. The fix
# stashes the original error in self._event_loop_error, sets is_shutdown +
# notifies in _executor_loop_cleanup, and re-raises the error from
# _await_single_response so callers exit promptly with a meaningful message.
#
# We exercise the actual PyExecutor methods by binding them to a lightweight
# stub that carries only the attributes those methods touch.
# ---------------------------------------------------------------------------


class _ResponseStub:
    """Minimal stub carrying only the state used by _await_single_response."""

    def __init__(self):
        self._response_channel = ResponseChannel()
        self.is_shutdown = False
        self._event_loop_error = None
        self._fatal_error = None
        # Set when the stashed error is handed to a caller: that is what tells
        # the rank-crash kill the crash was already reported and the world does
        # not need tearing down.
        self._event_loop_error_delivered = threading.Event()

    # Bind the real production method so the test exercises real code.
    _await_single_response = PyExecutor._await_single_response
    # And the members it reads: the terminal error and the delivery mark.
    execution_error = PyExecutor.execution_error
    _mark_loop_error_delivered = PyExecutor._mark_loop_error_delivered


class TestAwaitSingleResponseShutdown:
    """_await_single_response must not block forever when the event loop dies."""

    def test_returns_response_when_available(self):
        """Normal path: response exists, returned and consumed."""
        stub = _ResponseStub()
        stub._response_channel.responses = {7: ["resp_a", "resp_b"]}

        result = stub._await_single_response(id=7, timeout=1.0)
        assert result == ["resp_a", "resp_b"]
        assert 7 not in stub._response_channel.responses

    def test_returns_response_even_during_shutdown(self):
        """If a response was enqueued before shutdown it is still returned;
        the shutdown branch only fires when nothing is queued for this id."""
        stub = _ResponseStub()
        stub.is_shutdown = True
        stub._event_loop_error = RuntimeError("crash")
        stub._response_channel.responses = {7: ["resp"]}

        result = stub._await_single_response(id=7, timeout=1.0)
        assert result == ["resp"]

    def test_raises_on_shutdown_with_event_loop_error(self):
        """When the event loop crashed, _await_single_response surfaces the
        original error as RuntimeError instead of hanging."""
        stub = _ResponseStub()
        stub.is_shutdown = True
        stub._event_loop_error = RuntimeError("KV cache OOM")

        with pytest.raises(RuntimeError, match="Event loop terminated"):
            stub._await_single_response(id=42, timeout=1.0)

        # The caller now holds the original error, so the rank-crash kill must
        # stand down: this is the signal it waits out its grace for.
        assert stub._event_loop_error_delivered.is_set()

    def test_raises_on_shutdown_without_event_loop_error(self):
        """Shutdown without a stored error still raises rather than blocking
        — distinguishes "shutdown" from "timed out without shutdown"."""
        stub = _ResponseStub()
        stub.is_shutdown = True

        with pytest.raises(RuntimeError, match="Event loop shut down"):
            stub._await_single_response(id=42, timeout=1.0)

        # Nothing was delivered -- there was no error to deliver. Leaving the
        # gate clear keeps the kill armed, which is correct here.
        assert not stub._event_loop_error_delivered.is_set()

    def test_returns_empty_on_timeout(self):
        """Pre-fix behaviour: a bare timeout (no shutdown, no response) used
        to KeyError. The fix returns an empty list to match the documented
        timeout contract used elsewhere in the executor API."""
        stub = _ResponseStub()
        result = stub._await_single_response(id=99, timeout=0.01)
        assert result == []

    def test_wakes_up_when_shutdown_set_from_another_thread(self):
        """Real-world scenario: main thread is parked in
        _await_single_response while the event-loop thread crashes and
        triggers _executor_loop_cleanup, which sets is_shutdown + notifies.
        The waiter must wake and re-raise."""
        stub = _ResponseStub()
        original_error = RuntimeError("simulated event-loop crash")

        def crash_after_delay():
            time.sleep(0.05)
            stub._event_loop_error = original_error
            with stub._response_channel.response_cv:
                stub.is_shutdown = True
                stub._response_channel.response_cv.notify_all()

        crash_thread = threading.Thread(target=crash_after_delay, daemon=True)
        crash_thread.start()

        with pytest.raises(RuntimeError, match="Event loop terminated"):
            stub._await_single_response(id=1, timeout=5.0)

        crash_thread.join(timeout=1.0)


# ---------------------------------------------------------------------------
# Tests for _executor_loop_cleanup ordering (notify before PP wait).
# ---------------------------------------------------------------------------


class _CleanupStub:
    """Stub for _executor_loop_cleanup: records the order in which the
    shutdown notification and PP-handle wait happen."""

    _executor_events = None

    def __init__(self, pp_handles_raise=False):
        self._response_channel = ResponseChannel()
        self.is_shutdown = False
        self.shutdown_event = threading.Event()
        self.num_micro_batches = 1
        self.send_handles = {}
        self.send_schedule_handles = {}
        self.send_expected_batch_num_handles = {}
        self._pp_handles_raise = pp_handles_raise
        self._events: list = []
        self._staged_responses = []
        self._intake_window = threading.Event()

        response_cv = self._response_channel.response_cv
        original_notify = response_cv.notify_all

        def record_notify():
            self._events.append("notify_all")
            original_notify()

        response_cv.notify_all = record_notify

    def wait_on_pp_send_handles(self, handles, idx):
        self._events.append(f"wait_pp_{idx}")
        if self._pp_handles_raise:
            raise RuntimeError("PP send handle in bad state")

    _executor_loop_cleanup = PyExecutor._executor_loop_cleanup
    _flush_staged_responses = PyExecutor._flush_staged_responses


class TestExecutorLoopCleanup:
    """Cleanup must wake waiters BEFORE doing potentially-blocking PP work,
    and a PP-handle exception must not skip the shutdown notification."""

    def test_notify_happens_before_pp_wait(self):
        stub = _CleanupStub()
        stub._executor_loop_cleanup()

        assert stub._events[0] == "notify_all"
        assert "wait_pp_0" in stub._events
        assert stub._events.index("notify_all") < stub._events.index("wait_pp_0")
        assert stub.is_shutdown is True
        assert stub.shutdown_event.is_set()

    def test_pp_wait_exception_does_not_skip_notify(self):
        """If wait_on_pp_send_handles raises, the shutdown notification
        must still have happened (it ran first), and cleanup must not
        propagate the error so the executor thread terminates cleanly."""
        stub = _CleanupStub(pp_handles_raise=True)
        stub._executor_loop_cleanup()

        assert stub.is_shutdown is True
        assert "notify_all" in stub._events


_STATE_GENERATION_IN_PROGRESS = LlmRequestState.GENERATION_IN_PROGRESS
_STATE_GENERATION_TO_COMPLETE = LlmRequestState.GENERATION_TO_COMPLETE
_STATE_DISAGG_GENERATION_INIT = "_disagg_init_sentinel"
_STATE_DISAGG_GENERATION_TRANS_IN_PROGRESS = "_disagg_trans_sentinel"

# The sentinel mocks must expose the real state ints: the pad predicate
# compares state_value against the scheduler window bounds.
_SENTINEL_STATE_VALUES = {
    _STATE_DISAGG_GENERATION_INIT: LlmRequestState.DISAGG_GENERATION_INIT.value,
    _STATE_DISAGG_GENERATION_TRANS_IN_PROGRESS: LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS.value,
}


def _make_adp_request(
    state,
    *,
    request_id=1,
    llm_request_type=None,
    is_dummy_request=False,
    is_child=False,
    parent_request_id=None,
):
    req = make_llm_request_mock()
    req.state = state
    req.state_value = (
        state.value
        if isinstance(state, LlmRequestState)
        else _SENTINEL_STATE_VALUES.get(state, LlmRequestState.GENERATION_IN_PROGRESS.value)
    )
    req.py_request_id = request_id
    req.is_child = is_child
    req.parent_request_id = parent_request_id
    req.is_disagg_generation_init_state = state == _STATE_DISAGG_GENERATION_INIT
    req.is_disagg_generation_transmission_in_progress = (
        state == _STATE_DISAGG_GENERATION_TRANS_IN_PROGRESS
    )
    req.is_dummy_request = is_dummy_request
    req.is_attention_dp_dummy = False
    req.py_skip_gen_alloc_revert = False
    req.llm_request_type = llm_request_type
    req.py_seq_slot = None
    req.is_encoder_init_state = state == LlmRequestState.ENCODER_INIT
    req.is_context_init_state = state == LlmRequestState.CONTEXT_INIT
    req.is_generation_in_progress_state = state == _STATE_GENERATION_IN_PROGRESS
    req.py_encoder_output_ready_event = None
    return req


def _make_adp_executor(
    *,
    enable_attention_dp: bool = True,
    kv_cache_transceiver: object | None = object(),
    max_num_tokens: int = 8192,
    max_seq_len: int = 8192,
    kv_manager_max_seq_len: int | None = None,
    is_warmup: bool = False,
    benchmark_req_queues_size: int = 0,
    enable_adp_dummy_fixes: bool = True,
    enable_scheduler_aware_adp_dummy: bool | None = None,
    enable_non_overlap_adp_forward_intent: bool | None = None,
    peer_forward_intent: _ADPForwardIntent = _ADPForwardIntent.GENERATION,
    exclude_retiring_requests: bool = True,
    tp_size: int = 2,
) -> PyExecutor:
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor._num_skipped_forward_ctx_chunks = 0
    executor._num_reverted_ctx_tokens = 0
    executor.enable_attention_dp = enable_attention_dp
    executor.kv_cache_transceiver = kv_cache_transceiver
    executor.is_warmup = is_warmup
    executor.benchmark_req_queues_size = benchmark_req_queues_size
    executor._benchmark_fill_phase_active = False
    executor.num_fetch_requests = 0
    executor.active_requests = []
    executor.expected_num_active_requests = 1
    executor.max_num_active_requests = 8
    executor.max_total_draft_tokens = 0
    executor.enable_joint_kv_cache_reuse = False
    executor.max_num_tokens = max_num_tokens
    executor._adp_dummy_is_gen = True
    executor._pending_adp_dummy_request = None
    executor._enable_adp_dummy_fixes = enable_adp_dummy_fixes
    executor._enable_scheduler_aware_adp_dummy = (
        enable_adp_dummy_fixes
        if enable_scheduler_aware_adp_dummy is None
        else enable_scheduler_aware_adp_dummy
    )
    executor._enable_non_overlap_adp_forward_intent = (
        enable_adp_dummy_fixes
        if enable_non_overlap_adp_forward_intent is None
        else enable_non_overlap_adp_forward_intent
    )
    executor.model_engine = Mock(
        max_num_tokens=max_num_tokens,
        max_seq_len=max_seq_len,
        _dspark_confidence_enabled=False,
    )

    executor.dist = Mock()
    # Peers are modeled through peer_forward_intent; tp_size only tells the
    # executor whether attention DP has any peer at all.
    executor.dist.tp_size = tp_size
    executor.dist.cp_size = 1
    executor.dist.tp_rank = 0
    executor.dist.tp_allgather.side_effect = lambda value: [value]
    executor.dist.tp_allreduce.side_effect = lambda value, op: max(value, int(peer_forward_intent))
    executor.adp_router = Mock(exclude_retiring_requests=exclude_retiring_requests)

    executor.scheduler = Mock()
    executor.scheduler.scheduling_state_range = (
        LlmRequestState.CONTEXT_INIT,
        LlmRequestState.GENERATION_TO_COMPLETE,
    )
    executor.scheduler.is_request_in_schedulable_state.side_effect = lambda request: (
        RequestScheduler.is_request_in_schedulable_state(executor.scheduler, request)
    )

    kv_cache_manager = Mock()
    kv_cache_manager.mapping.has_cp_helix.return_value = False
    kv_cache_manager.get_num_available_tokens.return_value = 1 << 30
    kv_cache_manager.is_linear_attention = False
    kv_cache_manager.max_seq_len = (
        max_seq_len if kv_manager_max_seq_len is None else kv_manager_max_seq_len
    )
    kv_cache_manager.num_extra_kv_tokens = 0
    kv_cache_manager.tokens_per_block = 128
    kv_cache_manager.is_context_only_cache = False

    def _add_dummy(**kwargs):
        state = _STATE_GENERATION_IN_PROGRESS if kwargs["is_gen"] else LlmRequestState.CONTEXT_INIT
        req = _make_adp_request(
            state,
            request_id=kwargs["request_ids"][0],
            is_dummy_request=True,
        )
        if not kwargs["is_gen"]:
            req.context_remaining_length = kwargs["token_nums"][0]
        return [req]

    kv_cache_manager.add_dummy_requests.side_effect = _add_dummy
    executor.kv_cache_manager = kv_cache_manager

    executor.resource_manager = Mock()
    executor.resource_manager.get_resource_manager.return_value = None
    return executor


def _recorded_dummy_calls(executor: PyExecutor) -> list[dict[str, object]]:
    manager = executor.kv_cache_manager
    assert isinstance(manager, Mock)
    return [call.kwargs for call in manager.add_dummy_requests.call_args_list]


def _run_pad(stub: PyExecutor) -> None:
    stub._pad_attention_dp_dummy_request()


def _run_update_role(stub, candidates):
    PyExecutor._update_adp_dummy_role(stub, candidates)


def _make_adp_queue_item(request_type: RequestType, request_id: int = 1) -> RequestQueueItem:
    request = Mock(spec=ExecutorRequest, request_type=request_type)
    return RequestQueueItem(id=request_id, request=request)


def test_pad_dummy_skipped_for_single_rank_attention_dp():
    # tp1 attention DP (e.g. DWDP context workers) has no peer to keep in step.
    stub = _make_adp_executor(tp_size=1)
    stub.expected_num_active_requests = 1

    _run_pad(stub)

    assert _recorded_dummy_calls(stub) == []
    assert stub.active_requests == []


@pytest.mark.parametrize("capacity_only", [False, True])
def test_pad_dummy_single_rank_attention_dp_with_kv_connector(capacity_only: bool) -> None:
    # A connector that moves KV needs a forward pass to flush its finished
    # loads, so a tp1 rank still pads; a capacity-only connector does not.
    stub = _make_adp_executor(tp_size=1)
    stub.expected_num_active_requests = 1
    stub.kv_connector_manager = Mock(capacity_only=capacity_only)

    _run_pad(stub)

    assert len(_recorded_dummy_calls(stub)) == (0 if capacity_only else 1)


def test_adp_dummy_role_set_to_ctx_on_context_only_request():
    stub = _make_adp_executor()
    req = _make_adp_queue_item(RequestType.REQUEST_TYPE_CONTEXT_ONLY)
    _run_update_role(stub, [req])

    assert stub._adp_dummy_is_gen is False


def test_adp_dummy_role_set_to_gen_on_generation_only_request():
    stub = _make_adp_executor()
    stub._adp_dummy_is_gen = False
    req = _make_adp_queue_item(RequestType.REQUEST_TYPE_GENERATION_ONLY)
    _run_update_role(stub, [req])

    assert stub._adp_dummy_is_gen is True


def test_adp_dummy_role_flips_when_request_type_changes():
    stub = _make_adp_executor()
    ctx_req = _make_adp_queue_item(RequestType.REQUEST_TYPE_CONTEXT_ONLY)
    _run_update_role(stub, [ctx_req])
    assert stub._adp_dummy_is_gen is False

    gen_req = _make_adp_queue_item(RequestType.REQUEST_TYPE_GENERATION_ONLY)
    _run_update_role(stub, [gen_req])
    assert stub._adp_dummy_is_gen is True


def test_adp_dummy_role_unchanged_for_non_disagg_worker():
    stub = _make_adp_executor(kv_cache_transceiver=None)
    req = _make_adp_queue_item(RequestType.REQUEST_TYPE_CONTEXT_ONLY)
    _run_update_role(stub, [req])

    assert stub._adp_dummy_is_gen is True


def test_adp_dummy_role_unchanged_when_attention_dp_disabled():
    stub = _make_adp_executor(enable_attention_dp=False)
    req = _make_adp_queue_item(RequestType.REQUEST_TYPE_CONTEXT_ONLY)
    _run_update_role(stub, [req])

    assert stub._adp_dummy_is_gen is True


@pytest.mark.parametrize(
    "request_types",
    [
        [RequestType.REQUEST_TYPE_CONTEXT_ONLY, RequestType.REQUEST_TYPE_GENERATION_ONLY],
        [RequestType.REQUEST_TYPE_GENERATION_ONLY, RequestType.REQUEST_TYPE_CONTEXT_ONLY],
    ],
)
def test_adp_dummy_role_prefers_context_for_mixed_queued_requests(request_types):
    stub = _make_adp_executor()
    candidates = [
        _make_adp_queue_item(request_type, request_id)
        for request_id, request_type in enumerate(request_types, start=1)
    ]

    _run_update_role(stub, candidates)

    assert stub._adp_dummy_is_gen is False


@pytest.mark.parametrize("is_gen", [False, True])
def test_adp_dummy_role_unchanged_for_empty_queue(is_gen):
    stub = _make_adp_executor()
    stub._adp_dummy_is_gen = is_gen

    _run_update_role(stub, [])

    assert stub._adp_dummy_is_gen is is_gen


@pytest.mark.parametrize(
    "state",
    [
        _STATE_GENERATION_TO_COMPLETE,
        LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER,
    ],
)
def test_disabled_adp_dummy_fix_gate_preserves_pp_behavior(state):
    # PP configurations remain on the established dummy path.
    stub = _make_adp_executor(enable_adp_dummy_fixes=False)
    stub.active_requests = [_make_adp_request(state)]
    stub.expected_num_active_requests = 1

    _run_pad(stub)

    assert _recorded_dummy_calls(stub) == []
    assert len(stub.active_requests) == 1


def test_pad_dummy_added_when_only_to_complete_requests_disagg():
    # In disaggregated mode a GENERATION_TO_COMPLETE request is refused by
    # MicroBatchScheduler (no_schedule_after_state). When a peer has real
    # generation work, a rank holding only terminal requests must receive a
    # pad dummy or can_queue goes False fleet-wide.
    stub = _make_adp_executor()
    stub.active_requests = [_make_adp_request(_STATE_GENERATION_TO_COMPLETE)]
    stub.expected_num_active_requests = 2

    _run_pad(stub)

    assert len(_recorded_dummy_calls(stub)) == 1
    assert len(stub.active_requests) == 2


def test_pad_dummy_tolerates_active_request_overshoot():
    # A transient overshoot (len(active_requests) > expected_num_active_requests,
    # when disagg transfer-error requests linger a tick before cleanup) used to
    # trip a hard assert that crashed the gen loop on every ADP rank. It must now
    # warn and continue instead of raising.
    stub = _make_adp_executor()
    stub.active_requests = [
        _make_adp_request(_STATE_GENERATION_IN_PROGRESS),
        _make_adp_request(_STATE_GENERATION_IN_PROGRESS),
    ]
    stub.expected_num_active_requests = 1  # < len(active_requests) == 2

    # Must not raise AssertionError (the pre-fix behavior on overshoot).
    _run_pad(stub)

    # Both requests are schedulable, so no dummy is added; pin it so the test
    # cannot pass on an early return or a stray pad.
    assert _recorded_dummy_calls(stub) == []
    assert len(stub.active_requests) == 2


def test_pad_dummy_added_when_overshoot_has_no_schedulable_requests():
    # The branch that matters: overshoot AND nothing schedulable (all at
    # GENERATION_TO_COMPLETE) must still pad, or can_queue goes False
    # fleet-wide.
    stub = _make_adp_executor()
    stub.active_requests = [
        _make_adp_request(_STATE_GENERATION_TO_COMPLETE, request_id=1),
        _make_adp_request(_STATE_GENERATION_TO_COMPLETE, request_id=2),
    ]
    stub.expected_num_active_requests = 1  # < len(active_requests) == 2

    _run_pad(stub)

    assert len(_recorded_dummy_calls(stub)) == 1
    assert len(stub.active_requests) == 3


def test_pad_dummy_added_when_only_wait_scheduler_requests_disagg():
    # Gen-first mode on the context server: DISAGG_CONTEXT_WAIT_SCHEDULER
    # sits BELOW the scheduler's window [CONTEXT_INIT, GENERATION_TO_COMPLETE)
    # (no_schedule_until_state), so a rank holding only such requests
    # schedules batch=0. A peer's generation intent therefore requires a pad
    # dummy — the left-boundary mirror of the TO_COMPLETE case above.
    stub = _make_adp_executor()
    stub.active_requests = [_make_adp_request(LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER)]
    stub.expected_num_active_requests = 2

    _run_pad(stub)

    assert len(_recorded_dummy_calls(stub)) == 1
    assert len(stub.active_requests) == 2


def test_pad_dummy_tolerates_surplus_over_expected_on_busy_rank() -> None:
    # expected_num_active_requests is capped at max_num_active_requests after
    # the per-rank-load floor is applied, so a rank can legitimately end up
    # holding more requests than the router expected -- e.g. when a pad dummy
    # survives an iteration that was skipped fleet-wide and the next
    # gather_all_rank_states counts it. This used to trip a bare assert and
    # kill the executor event loop; a busy rank needs no dummy, so it must be
    # tolerated instead.
    stub = _make_adp_executor()
    stub.active_requests = [_make_adp_request(_STATE_GENERATION_IN_PROGRESS) for _ in range(3)]
    stub.expected_num_active_requests = 2

    _run_pad(stub)

    assert _recorded_dummy_calls(stub) == []
    assert len(stub.active_requests) == 3
    # Tolerating must not leak a mutated expectation to downstream consumers.
    assert stub.expected_num_active_requests == 2


def test_pad_dummy_still_added_when_surplus_requests_are_unschedulable() -> None:
    # Tolerating the surplus must not short-circuit padding. A rank can hold
    # more requests than expected AND have none of them schedulable (all parked
    # at GENERATION_TO_COMPLETE), in which case it still schedules batch=0 and
    # needs a dummy to stay in the forward-pass collectives.
    stub = _make_adp_executor()
    stub.active_requests = [_make_adp_request(_STATE_GENERATION_TO_COMPLETE) for _ in range(3)]
    stub.expected_num_active_requests = 2

    _run_pad(stub)

    assert len(_recorded_dummy_calls(stub)) == 1
    assert stub.expected_num_active_requests == 2


def test_encoder_init_uses_encoder_decoder_scheduler_state_window():
    stub = _make_adp_executor()
    stub.scheduler.scheduling_state_range = (
        LlmRequestState.ENCODER_INIT,
        LlmRequestState.GENERATION_TO_COMPLETE,
    )
    stub.active_requests = [_make_adp_request(LlmRequestState.ENCODER_INIT)]
    stub.expected_num_active_requests = 1

    _run_pad(stub)

    assert _recorded_dummy_calls(stub) == []
    assert len(stub.active_requests) == 1


@pytest.mark.parametrize(
    "state",
    [
        LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER,
        LlmRequestState.DISAGG_GENERATION_INIT,
        LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
    ],
)
def test_encoder_decoder_disagg_wait_and_transfer_states_are_not_schedulable(state):
    stub = _make_adp_executor()
    stub.scheduler.scheduling_state_range = (
        LlmRequestState.ENCODER_INIT,
        LlmRequestState.GENERATION_TO_COMPLETE,
    )
    stub.active_requests = [_make_adp_request(state)]
    stub.expected_num_active_requests = 2

    _run_pad(stub)

    assert len(_recorded_dummy_calls(stub)) == 1
    assert len(stub.active_requests) == 2


def test_decoder_context_waiting_for_encoder_output_is_not_counted():
    stub = _make_adp_executor()
    request = _make_adp_request(LlmRequestState.CONTEXT_INIT)
    request.py_encoder_output_ready_event = Mock()
    request.py_encoder_output_ready_event.query.return_value = False
    stub.active_requests = [request]
    stub.expected_num_active_requests = 2

    _run_pad(stub)

    assert len(_recorded_dummy_calls(stub)) == 1
    assert len(stub.active_requests) == 2


def test_pad_does_not_warn_when_surplus_is_only_retiring_requests():
    stub = _make_adp_executor()
    stub.active_requests = [
        _make_adp_request(_STATE_GENERATION_IN_PROGRESS, request_id=1),
        _make_adp_request(_STATE_GENERATION_TO_COMPLETE, request_id=2),
        _make_adp_request(_STATE_GENERATION_TO_COMPLETE, request_id=3),
    ]
    stub.expected_num_active_requests = 1

    with patch("tensorrt_llm._torch.pyexecutor.py_executor.logger") as mock_logger:
        _run_pad(stub)

    assert mock_logger.warning.call_count == 0
    assert _recorded_dummy_calls(stub) == []


def test_pad_still_warns_on_a_genuine_routable_surplus():
    stub = _make_adp_executor()
    stub.active_requests = [
        _make_adp_request(_STATE_GENERATION_IN_PROGRESS, request_id=1),
        _make_adp_request(_STATE_GENERATION_IN_PROGRESS, request_id=2),
    ]
    stub.expected_num_active_requests = 1

    with patch("tensorrt_llm._torch.pyexecutor.py_executor.logger") as mock_logger:
        _run_pad(stub)

    assert mock_logger.warning.call_count == 1
    assert "exceeds expected_num_active_requests" in mock_logger.warning.call_args[0][0]


def _run_non_adp_fetch(active_requests, *, exclude_retiring_requests, max_num_active_requests=4):
    """Drive the non-attention-DP branch of ``_fetch_new_requests``.

    Returns the ``total_num_live_requests`` handed to the queue wait and the
    ``total_num_active_requests`` that admission subtracts from its capacity.
    """
    stub = types.SimpleNamespace(
        enable_attention_dp=False,
        adp_router=Mock(exclude_retiring_requests=exclude_retiring_requests),
        max_num_active_requests=max_num_active_requests,
        canceled_req_ids=[],
        enable_iter_perf_stats=False,
        num_fetch_requests=0,
        dist=Mock(cp_config={}, cp_rank=0, cp_size=1, rank=0),
        kv_cache_transceiver=None,
        _should_exclude_last_generation_logits=lambda: False,
        _kv_load_tracker=KvLoadTracker(None, rank=0, enabled=False),
        _kv_cache_capacity={},
        track_unique_tokens=False,
        _postlaunch_build=False,
        _is_kv_manager_v2=False,
        _num_embeddings=1234,
    )
    seen = {}
    stub._cancel_queued_requests = types.MethodType(PyExecutor._cancel_queued_requests, stub)
    stub._stage_postlaunch_items = types.MethodType(PyExecutor._stage_postlaunch_items, stub)
    stub._fetch_and_enqueue_requests = lambda waiting_queue, live, **kw: seen.update(live=live)

    def _pop(waiting_queue, total_num_active_requests, all_ranks_num_active_requests):
        seen["active"] = total_num_active_requests
        seen["all_ranks"] = all_ranks_num_active_requests
        return [], {}

    stub._pop_from_waiting_queue = _pop
    with patch(
        "tensorrt_llm._torch.pyexecutor.py_executor.merge_requests", return_value=[]
    ) as merge:
        assert PyExecutor._fetch_new_requests(stub, Mock(), active_requests) == []
    merge.assert_called_once()
    return seen


def test_non_adp_admission_excludes_retiring_requests_with_headroom():
    """A context server under overlap: every request retires one iteration late.

    With ``max_batch_size`` 4 and the previous batch's 4 requests all retiring,
    admission must see an empty pool so it can seat a full replacement batch in
    the headroom (nvbug 6919819); counting the retirees capped every refill at
    the seats the previous iteration had left unused. The retirees still count
    as live, so the idle wait does not block while they are resident.
    """
    retiring = [_make_adp_request(_STATE_GENERATION_TO_COMPLETE, request_id=i) for i in range(4)]

    seen = _run_non_adp_fetch(retiring, exclude_retiring_requests=True)

    assert seen == {"live": 4, "active": 0, "all_ranks": None}


def test_non_adp_admission_counts_retiring_requests_without_headroom():
    """Without the headroom a retiring request still holds one of the B seats."""
    active = [
        _make_adp_request(_STATE_GENERATION_TO_COMPLETE, request_id=1),
        _make_adp_request(_STATE_GENERATION_IN_PROGRESS, request_id=2),
    ]

    seen = _run_non_adp_fetch(active, exclude_retiring_requests=False)

    assert seen == {"live": 2, "active": 2, "all_ranks": None}


def test_non_adp_admission_keeps_counting_requests_that_are_not_retiring():
    active = [
        _make_adp_request(LlmRequestState.CONTEXT_INIT, request_id=1),
        _make_adp_request(_STATE_GENERATION_IN_PROGRESS, request_id=2),
        _make_adp_request(_STATE_GENERATION_TO_COMPLETE, request_id=3),
    ]

    seen = _run_non_adp_fetch(active, exclude_retiring_requests=True)

    assert seen == {"live": 3, "active": 2, "all_ranks": None}


@pytest.mark.parametrize(
    ("exclude_retiring_requests", "expected_admitted_ids"),
    [(True, [10, 11, 12, 13]), (False, [])],
)
def test_non_adp_fetch_pops_a_full_batch_beside_retiring_requests(
    exclude_retiring_requests, expected_admitted_ids
):
    """Run the real waiting-queue pop: 4 retiring, 4 waiting, capacity 4.

    With the overlap headroom the whole waiting batch is admitted beside the
    retiring requests; without it the retiring requests fill every seat. Either
    way the retiring requests still count as live for the idle wait.
    """
    retiring = [_make_adp_request(_STATE_GENERATION_TO_COMPLETE, request_id=i) for i in range(4)]
    waiting_queue = FCFSWaitingQueue()
    waiting_queue.add_requests(RequestQueueItem(10 + i) for i in range(4))
    stub = types.SimpleNamespace(
        enable_attention_dp=False,
        adp_router=Mock(exclude_retiring_requests=exclude_retiring_requests),
        max_num_active_requests=4,
        is_benchmark_disagg=False,
        canceled_req_ids=[],
        enable_iter_perf_stats=False,
        num_fetch_requests=0,
        dist=Mock(cp_config={}, cp_rank=0, cp_size=1, rank=0, tp_size=1),
        kv_cache_transceiver=None,
        _should_exclude_last_generation_logits=lambda: False,
        _kv_load_tracker=KvLoadTracker(None, rank=0, enabled=False),
        _kv_cache_capacity={},
        track_unique_tokens=False,
        _postlaunch_build=False,
        _is_kv_manager_v2=False,
        _num_embeddings=123,
    )
    for name in (
        "_get_request_admission_capacity",
        "_pop_from_waiting_queue",
        "_cancel_queued_requests",
        "_stage_postlaunch_items",
    ):
        setattr(stub, name, types.MethodType(getattr(PyExecutor, name), stub))
    live = []
    stub._fetch_and_enqueue_requests = lambda queue, num_live, **kw: live.append(num_live)

    with patch(
        "tensorrt_llm._torch.pyexecutor.py_executor.merge_requests",
        side_effect=lambda new_requests, **_: list(new_requests),
    ):
        admitted = PyExecutor._fetch_new_requests(stub, waiting_queue, retiring)

    admitted_ids = []
    for item in admitted:
        assert isinstance(item, RequestQueueItem)
        admitted_ids.append(item.id)
    assert admitted_ids == expected_admitted_ids
    assert [item.id for item in waiting_queue] == [10, 11, 12, 13][len(expected_admitted_ids) :]
    assert live == [4]
    assert stub.num_fetch_requests == len(expected_admitted_ids)


def test_generic_disagg_adp_mixed_rank_states_stay_queueable():
    # The generic non-PP path must give both ranks a non-empty scheduled batch:
    # one rank schedules its real request, while the terminal-only rank
    # schedules the dummy inserted for the scheduler-excluded request.
    busy_rank = _make_adp_executor()
    busy_rank.active_requests = [_make_adp_request(_STATE_GENERATION_IN_PROGRESS)]
    busy_rank.expected_num_active_requests = 2
    terminal_rank = _make_adp_executor()
    terminal_rank.active_requests = [_make_adp_request(_STATE_GENERATION_TO_COMPLETE)]
    terminal_rank.expected_num_active_requests = 2

    _run_pad(busy_rank)
    _run_pad(terminal_rank)

    assert _recorded_dummy_calls(busy_rank) == []
    assert len(_recorded_dummy_calls(terminal_rank)) == 1
    rank_batch_sizes = [
        busy_rank._count_schedulable_active_requests(),
        terminal_rank._count_schedulable_active_requests(),
    ]
    assert rank_batch_sizes == [1, 1]

    for stub, batch_size in zip((busy_rank, terminal_rank), rank_batch_sizes, strict=True):
        stub.dist.tp_cp_allgather_int64 = Mock(
            return_value=np.array([[size] for size in rank_batch_sizes])
        )
        can_queue, can_queue_this_rank = PyExecutor._can_queue(
            stub, types.SimpleNamespace(batch_size=batch_size)
        )

        assert can_queue is True
        assert can_queue_this_rank is True
        PyExecutor._finalize_adp_dummy_allocation(stub, can_queue)

    assert terminal_rank._pending_adp_dummy_request is None


def test_pad_dummy_allocation_failure_skips_padding():
    # add_dummy_requests returns None when the rank has no free cache
    # resources for even a 1-token dummy (possible while non-schedulable
    # requests still hold theirs). Padding must degrade to a skipped
    # iteration, not crash on an unchecked [0].
    stub = _make_adp_executor()
    stub.active_requests = [_make_adp_request(_STATE_GENERATION_TO_COMPLETE)]
    stub.expected_num_active_requests = 2
    stub.kv_cache_manager.add_dummy_requests.side_effect = None
    stub.kv_cache_manager.add_dummy_requests.return_value = None

    _run_pad(stub)

    assert len(stub.active_requests) == 1
    assert not any(r.is_attention_dp_dummy for r in stub.active_requests)


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param({"return_value": None}, id="returns_none"),
        pytest.param({"side_effect": OutOfPagesError("no pages")}, id="raises_out_of_pages"),
    ],
)
def test_legacy_pad_dummy_allocation_failure_skips_padding(failure):
    # Ranks without the ADP dummy fixes take the legacy branch, where a
    # KV-saturated rank still has to survive a refused dummy allocation.
    # Crashing here kills the event-loop thread and hangs every peer in the
    # can_queue allgather until the hang detector fires.
    stub = _make_adp_executor(enable_adp_dummy_fixes=False)
    stub.active_requests = [_make_adp_request(_STATE_DISAGG_GENERATION_INIT)]
    stub.expected_num_active_requests = 1
    stub.kv_cache_manager.add_dummy_requests.side_effect = None
    stub.kv_cache_manager.add_dummy_requests.configure_mock(**failure)

    _run_pad(stub)

    assert stub.kv_cache_manager.add_dummy_requests.call_count == 1
    assert len(stub.active_requests) == 1
    assert not any(r.is_attention_dp_dummy for r in stub.active_requests)


def test_adp_pad_dummy_checks_minimal_context_capacity():
    stub = _make_adp_executor(
        max_num_tokens=4096,
        peer_forward_intent=_ADPForwardIntent.CONTEXT,
    )
    stub.kv_cache_manager.get_num_available_tokens.return_value = 0

    _run_pad(stub)

    stub.kv_cache_manager.get_num_available_tokens.assert_called_once_with(
        token_num_upper_bound=1, max_num_draft_tokens=0
    )
    stub.kv_cache_manager.add_dummy_requests.assert_not_called()
    assert stub._pending_adp_dummy_request is None


def test_adp_pad_dummy_ctx_preserves_helix_two_token_minimum():
    stub = _make_adp_executor(
        max_num_tokens=4096,
        peer_forward_intent=_ADPForwardIntent.CONTEXT,
    )
    stub.kv_cache_manager.mapping.has_cp_helix.return_value = True
    stub.kv_cache_manager.get_num_available_tokens.return_value = 2

    _run_pad(stub)

    stub.kv_cache_manager.get_num_available_tokens.assert_called_once_with(
        token_num_upper_bound=2, max_num_draft_tokens=0
    )
    assert len(_recorded_dummy_calls(stub)) == 1
    # add_dummy_requests applies the same Helix minimum when constructing the
    # request; keep the caller's generic context minimum at one token.
    assert _recorded_dummy_calls(stub)[0]["token_nums"] == [1]


def test_adp_pad_dummy_checks_full_generation_capacity():
    stub = _make_adp_executor()
    stub.kv_cache_manager.get_num_available_tokens.return_value = 0

    _run_pad(stub)

    stub.kv_cache_manager.get_num_available_tokens.assert_called_once_with(
        token_num_upper_bound=1, max_num_draft_tokens=0
    )
    stub.kv_cache_manager.add_dummy_requests.assert_not_called()
    assert stub._pending_adp_dummy_request is None


def test_adp_pad_dummy_capacity_includes_draft_reserve():
    stub = _make_adp_executor()
    stub.max_total_draft_tokens = 3
    stub.kv_cache_manager.get_num_available_tokens.return_value = 3

    _run_pad(stub)

    stub.kv_cache_manager.get_num_available_tokens.assert_called_once_with(
        token_num_upper_bound=4, max_num_draft_tokens=3
    )
    stub.kv_cache_manager.add_dummy_requests.assert_not_called()
    assert stub._pending_adp_dummy_request is None


def test_pad_dummy_spec_allocation_failure_rolls_back_kv_candidate():
    stub = _make_adp_executor()
    terminal_request = _make_adp_request(_STATE_GENERATION_TO_COMPLETE)
    stub.active_requests = [terminal_request]
    stub.expected_num_active_requests = 2
    spec_resource_manager = Mock()
    spec_resource_manager.add_dummy_requests.side_effect = NoFreeSlotsError("No free slots")
    stub.resource_manager.get_resource_manager.return_value = spec_resource_manager

    _run_pad(stub)

    assert stub.active_requests == [terminal_request]
    assert stub._pending_adp_dummy_request is None
    stub.kv_cache_manager.free_resources.assert_called_once()


def test_adp_dummy_peer_empty_rolls_back_and_retry_succeeds():
    stub = _make_adp_executor()
    spec_resource_manager = Mock()
    stub.resource_manager.get_resource_manager.return_value = spec_resource_manager
    terminal_request = _make_adp_request(_STATE_GENERATION_TO_COMPLETE)
    stub.active_requests = [terminal_request]
    stub.expected_num_active_requests = 2

    _run_pad(stub)
    first_dummy = stub._pending_adp_dummy_request
    assert first_dummy is not None

    stub.dist.tp_cp_allgather_int64 = Mock(return_value=np.array([[1], [0]]))
    can_queue, _ = PyExecutor._can_queue(stub, types.SimpleNamespace(batch_size=1))
    assert can_queue is False
    PyExecutor._finalize_adp_dummy_allocation(stub, can_queue)

    assert stub.active_requests == [terminal_request]
    spec_resource_manager.free_resources.assert_called_once_with(first_dummy)
    stub.kv_cache_manager.free_resources.assert_called_once_with(first_dummy)

    stub.dist.tp_cp_allgather_int64 = Mock(return_value=np.array([[1], [1]]))
    _run_pad(stub)
    second_dummy = stub._pending_adp_dummy_request
    assert second_dummy is not None
    assert second_dummy is not first_dummy

    can_queue, _ = PyExecutor._can_queue(stub, types.SimpleNamespace(batch_size=1))
    assert can_queue is True
    PyExecutor._finalize_adp_dummy_allocation(stub, can_queue)

    assert stub._pending_adp_dummy_request is None
    assert stub.active_requests == [terminal_request, second_dummy]
    assert spec_resource_manager.add_dummy_requests.call_count == 2
    spec_resource_manager.free_resources.assert_called_once_with(first_dummy)
    stub.kv_cache_manager.free_resources.assert_called_once_with(first_dummy)


def test_adp_dummy_rollback_only_frees_pending_candidate():
    stub = _make_adp_executor()
    prior_dummy = _make_adp_request(
        _STATE_GENERATION_IN_PROGRESS, request_id=10, is_dummy_request=True
    )
    prior_dummy.is_attention_dp_dummy = True
    current_dummy = _make_adp_request(
        _STATE_GENERATION_IN_PROGRESS, request_id=11, is_dummy_request=True
    )
    current_dummy.is_attention_dp_dummy = True
    stub.active_requests = [prior_dummy, current_dummy]
    stub._pending_adp_dummy_request = current_dummy

    PyExecutor._finalize_adp_dummy_allocation(stub, can_queue=False)

    assert stub.active_requests == [prior_dummy]
    stub.kv_cache_manager.free_resources.assert_called_once_with(current_dummy)


def test_adp_dummy_post_prepare_rollback_uses_normal_termination():
    stub = _make_adp_executor()
    dummy_request = _make_adp_request(_STATE_GENERATION_IN_PROGRESS, is_dummy_request=True)
    dummy_request.is_attention_dp_dummy = True
    dummy_request.py_seq_slot = 3
    stub.active_requests = [dummy_request]
    stub._pending_adp_dummy_request = dummy_request
    stub._terminate_request = Mock()

    PyExecutor._finalize_adp_dummy_allocation(stub, can_queue=False)

    stub._terminate_request.assert_called_once_with(dummy_request)
    stub.kv_cache_manager.free_resources.assert_not_called()
    assert stub.active_requests == []


def test_pad_dummy_skips_when_active_request_present():
    stub = _make_adp_executor()
    stub.active_requests = [_make_adp_request(_STATE_GENERATION_IN_PROGRESS)]
    stub.expected_num_active_requests = 1

    _run_pad(stub)

    assert _recorded_dummy_calls(stub) == []
    assert len(stub.active_requests) == 1


@pytest.mark.parametrize(
    ("max_num_tokens", "model_max_seq_len", "manager_max_seq_len"),
    [
        (4096, 8232, 8233),
        (16384, 8232, 8233),
        (16384, 16384, 8192),
    ],
)
def test_pad_dummy_ctx_uses_minimal_prompt_independent_of_configured_limits(
    max_num_tokens,
    model_max_seq_len,
    manager_max_seq_len,
):
    # max_num_tokens is a batch-wide scheduling limit, not a target length for
    # the single synthetic context request.
    stub = _make_adp_executor(
        max_num_tokens=max_num_tokens,
        max_seq_len=model_max_seq_len,
        kv_manager_max_seq_len=manager_max_seq_len,
        peer_forward_intent=_ADPForwardIntent.CONTEXT,
    )
    stub.expected_num_active_requests = 1

    _run_pad(stub)

    assert len(_recorded_dummy_calls(stub)) == 1
    call = _recorded_dummy_calls(stub)[0]
    assert call["token_nums"] == [1]
    assert call["is_gen"] is False
    assert stub.active_requests[-1].state == LlmRequestState.CONTEXT_INIT


def test_pad_dummy_gen_keeps_default_token_nums():
    stub = _make_adp_executor(max_num_tokens=4096)
    stub._adp_dummy_is_gen = True
    stub.expected_num_active_requests = 1

    _run_pad(stub)

    assert len(_recorded_dummy_calls(stub)) == 1
    call = _recorded_dummy_calls(stub)[0]
    assert call["token_nums"] is None
    assert call["is_gen"] is True
    assert stub.active_requests[-1].state == _STATE_GENERATION_IN_PROGRESS


def _make_cleanup_stub(active_requests):
    stub = Mock()
    stub.active_requests = list(active_requests)
    return stub


def test_attention_dp_dummy_cleanup_removes_dummy_that_is_not_last():
    dummy = Mock(is_attention_dp_dummy=True, py_request_id=17)
    real_request = Mock(is_attention_dp_dummy=False, py_request_id=18)
    stub = _make_cleanup_stub([dummy, real_request])

    PyExecutor._terminate_attention_dp_dummy_requests(stub)

    assert stub.active_requests == [real_request]
    assert dummy.state == LlmRequestState.GENERATION_COMPLETE
    stub.inflight_req_ids.erase.assert_called_once_with(17)
    stub._terminate_request.assert_called_once_with(dummy)


def test_attention_dp_dummy_cleanup_preserves_real_requests():
    real_request = Mock(is_attention_dp_dummy=False, py_request_id=19)
    stub = _make_cleanup_stub([real_request])

    PyExecutor._terminate_attention_dp_dummy_requests(stub)

    assert stub.active_requests == [real_request]
    stub.inflight_req_ids.erase.assert_not_called()
    stub._terminate_request.assert_not_called()


def test_update_request_states_uses_common_dummy_cleanup():
    stub = Mock()
    scheduled_requests = Mock(context_requests=[])

    PyExecutor._update_request_states_tp(stub, scheduled_requests)

    stub._terminate_attention_dp_dummy_requests.assert_called_once_with()


@pytest.mark.parametrize(
    "cp_type,cp_size",
    [(CpType.ULYSSES, 1), (CpType.RING, 1), (CpType.HELIX, 1), (CpType.ULYSSES, 2)],
)
def test_update_request_states_takes_tp_path(cp_type, cp_size):
    stub = Mock(dist=Mock(cp_config={"cp_type": cp_type}, cp_size=cp_size))
    scheduled_requests = Mock(context_requests=[])

    PyExecutor._update_request_states(stub, scheduled_requests)

    stub._update_request_states_tp.assert_called_once_with(scheduled_requests)


def test_update_request_states_rejects_unsupported_cp_type_with_context_parallelism():
    stub = Mock(dist=Mock(cp_config={"cp_type": CpType.RING}, cp_size=2))

    with pytest.raises(NotImplementedError, match="Unsupported cp type RING"):
        PyExecutor._update_request_states(stub, Mock(context_requests=[]))

    stub._update_request_states_tp.assert_not_called()


def test_overlap_adp_preserves_legacy_role_without_forward_intent_collective():
    stub = _make_adp_executor(
        max_num_tokens=4096,
        enable_scheduler_aware_adp_dummy=False,
        enable_non_overlap_adp_forward_intent=False,
    )
    stub._adp_dummy_is_gen = False
    stub.expected_num_active_requests = 1

    _run_pad(stub)

    assert len(_recorded_dummy_calls(stub)) == 1
    assert _recorded_dummy_calls(stub)[0]["token_nums"] == [1]
    assert _recorded_dummy_calls(stub)[0]["is_gen"] is False
    stub.dist.tp_allreduce.assert_not_called()


def test_pad_dummy_ctx_uses_minimal_prompt_when_max_num_tokens_missing():
    stub = _make_adp_executor(
        max_num_tokens=None,
        peer_forward_intent=_ADPForwardIntent.CONTEXT,
    )
    stub.expected_num_active_requests = 1

    _run_pad(stub)

    assert len(_recorded_dummy_calls(stub)) == 1
    assert _recorded_dummy_calls(stub)[0]["token_nums"] == [1]


def test_pad_dummy_not_added_when_all_ranks_only_await_kv_transfer():
    stub = _make_adp_executor(
        max_num_tokens=4096,
        peer_forward_intent=_ADPForwardIntent.NONE,
    )
    stub.active_requests = [_make_adp_request(_STATE_DISAGG_GENERATION_INIT)]
    stub.expected_num_active_requests = 1

    _run_pad(stub)

    assert _recorded_dummy_calls(stub) == []
    assert stub._adp_dummy_is_gen is True
    stub.dist.tp_allreduce.assert_called_once_with(int(_ADPForwardIntent.NONE), op=ReduceOp.MAX)


def test_pad_dummy_context_role_re_evaluated_while_local_rank_drains():
    stub = _make_adp_executor(
        max_num_tokens=4096,
        peer_forward_intent=_ADPForwardIntent.CONTEXT,
    )
    stub._adp_dummy_is_gen = True
    stub.active_requests = [_make_adp_request(_STATE_DISAGG_GENERATION_INIT)]
    stub.expected_num_active_requests = 1

    _run_pad(stub)

    assert len(_recorded_dummy_calls(stub)) == 1
    assert _recorded_dummy_calls(stub)[0]["token_nums"] == [1]
    assert _recorded_dummy_calls(stub)[0]["is_gen"] is False


def test_compute_adp_dummy_tokens_splits_context_and_generation_work():
    scheduled_requests = types.SimpleNamespace(
        context_requests=[
            types.SimpleNamespace(
                is_attention_dp_dummy=True,
                context_chunk_size=1,
            ),
            types.SimpleNamespace(
                is_attention_dp_dummy=False,
                context_chunk_size=2048,
            ),
        ],
        generation_requests=[
            types.SimpleNamespace(
                is_attention_dp_dummy=True,
                py_draft_tokens=[1, 1, 1],
            ),
            types.SimpleNamespace(
                is_attention_dp_dummy=False,
                py_draft_tokens=[1, 1],
            ),
        ],
    )

    ctx_tokens, gen_tokens = PyExecutor._compute_adp_dummy_tokens((scheduled_requests))

    assert ctx_tokens == 1
    assert gen_tokens == 4


def test_pad_dummy_no_op_when_attention_dp_disabled():
    stub = _make_adp_executor(enable_attention_dp=False)
    stub.active_requests = [_make_adp_request(_STATE_GENERATION_TO_COMPLETE)]
    stub.expected_num_active_requests = 1

    _run_pad(stub)

    assert _recorded_dummy_calls(stub) == []


# ---------------------------------------------------------------------------
# Empty *scheduled* batch padding: a rank whose only active request does not fit
# the free KV cache is skipped by _pad_attention_dp_dummy_request, yet its empty
# scheduled batch vetoes the fleet-wide forward pass in _can_queue.
# ---------------------------------------------------------------------------
def _run_pad_empty(stub, scheduled_batch):
    for helper in (
        "_count_schedulable_active_requests",
        "_has_adp_dummy_kv_capacity",
        "_should_skip_dummy_for_benchmark_disagg",
    ):
        setattr(stub, helper, types.MethodType(getattr(PyExecutor, helper), stub))
    PyExecutor._pad_empty_attention_dp_batch(stub, scheduled_batch)


def _unfittable_rank(**kwargs):
    """A rank holding one active request the capacity scheduler could not fit."""
    stub = _make_adp_executor(**kwargs)
    stub.active_requests = [_make_adp_request(_STATE_GENERATION_IN_PROGRESS)]
    stub.expected_num_active_requests = 1
    return stub, ScheduledRequests()


@pytest.mark.parametrize("has_local_request", [False, True])
def test_pad_empty_batch_adds_generation_dummy_to_scheduled_batch(has_local_request: bool) -> None:
    stub, scheduled_batch = _unfittable_rank()
    if not has_local_request:
        # Local cancellation can empty this owner while peers still need forward.
        stub.active_requests = []

    _run_pad_empty(stub, scheduled_batch)

    assert scheduled_batch.batch_size == 1
    assert len(scheduled_batch.generation_requests) == 1
    dummy = scheduled_batch.generation_requests[0]
    assert dummy.is_attention_dp_dummy is True
    assert dummy in stub.active_requests
    # Post-schedule padding uses a generation dummy for both a starved owner
    # and an owner left empty by cancellation.
    assert _recorded_dummy_calls(stub)[0]["is_gen"] is True
    assert _recorded_dummy_calls(stub)[0]["token_nums"] is None


def test_pad_empty_batch_uses_context_dummy_on_context_only_cache():
    stub, scheduled_batch = _unfittable_rank()
    stub.kv_cache_manager.is_context_only_cache = True
    stub.max_total_draft_tokens = 3

    _run_pad_empty(stub, scheduled_batch)

    assert scheduled_batch.batch_size == 1
    assert scheduled_batch.generation_requests == []
    assert len(scheduled_batch.context_requests) == 1
    dummy = scheduled_batch.context_requests[0]
    assert dummy.is_attention_dp_dummy is True
    assert dummy in stub.active_requests
    call = _recorded_dummy_calls(stub)[0]
    assert call["is_gen"] is False
    assert call["token_nums"] == [1]
    assert call["max_num_draft_tokens"] == 0
    assert stub._pending_adp_dummy_request is dummy


@pytest.mark.parametrize("enable_non_overlap_adp_forward_intent", [False, True])
def test_pad_dummy_is_context_on_context_only_cache(
    enable_non_overlap_adp_forward_intent: bool,
) -> None:
    # The default role and the peers' intent say generation, but a
    # context-only cache cannot run a generation row.
    stub = _make_adp_executor(
        enable_non_overlap_adp_forward_intent=enable_non_overlap_adp_forward_intent,
        peer_forward_intent=_ADPForwardIntent.GENERATION,
    )
    stub.kv_cache_manager.is_context_only_cache = True
    stub.expected_num_active_requests = 1

    _run_pad(stub)

    assert len(_recorded_dummy_calls(stub)) == 1
    call = _recorded_dummy_calls(stub)[0]
    assert call["is_gen"] is False
    assert call["token_nums"] == [1]
    assert stub._adp_dummy_is_gen is False


def test_pad_dummy_keeps_generation_role_on_full_cache():
    stub = _make_adp_executor(peer_forward_intent=_ADPForwardIntent.GENERATION)
    stub.expected_num_active_requests = 1

    _run_pad(stub)

    assert len(_recorded_dummy_calls(stub)) == 1
    assert _recorded_dummy_calls(stub)[0]["is_gen"] is True


def test_pad_empty_batch_context_dummy_checks_capacity_without_draft_reserve():
    stub, scheduled_batch = _unfittable_rank()
    stub.kv_cache_manager.is_context_only_cache = True
    stub.max_total_draft_tokens = 3
    # The dummy role can still say generation when no transceiver drives it.
    stub._adp_dummy_is_gen = True
    stub.kv_cache_manager.get_num_available_tokens.return_value = 1

    _run_pad_empty(stub, scheduled_batch)

    stub.kv_cache_manager.get_num_available_tokens.assert_called_once_with(
        token_num_upper_bound=1, max_num_draft_tokens=0
    )
    assert len(scheduled_batch.context_requests) == 1


def test_pad_empty_batch_no_op_when_batch_is_not_empty():
    stub, scheduled_batch = _unfittable_rank()
    scheduled_batch.context_requests_chunking = [
        _make_adp_request(_STATE_GENERATION_IN_PROGRESS, request_id=7)
    ]

    _run_pad_empty(stub, scheduled_batch)

    assert _recorded_dummy_calls(stub) == []
    assert scheduled_batch.generation_requests == []


def test_pad_empty_batch_no_op_for_single_rank_attention_dp():
    # tp1 attention DP (e.g. DWDP context workers) has no peer whose collectives
    # an empty batch would stall, so a padding forward is pure waste.
    stub, scheduled_batch = _unfittable_rank(tp_size=1)

    _run_pad_empty(stub, scheduled_batch)

    assert _recorded_dummy_calls(stub) == []
    assert scheduled_batch.batch_size == 0
    assert stub._pending_adp_dummy_request is None


@pytest.mark.parametrize("capacity_only", [False, True])
def test_pad_empty_batch_single_rank_attention_dp_with_kv_connector(
    capacity_only: bool,
) -> None:
    # A canceled connector load frees its slot only after a forward pass flushes
    # its response, so a tp1 rank with a KV-moving connector still pads.
    stub, scheduled_batch = _unfittable_rank(tp_size=1)
    stub.kv_connector_manager = Mock(capacity_only=capacity_only)

    _run_pad_empty(stub, scheduled_batch)

    assert scheduled_batch.batch_size == (0 if capacity_only else 1)


def test_pad_empty_batch_no_op_when_attention_dp_disabled():
    stub, scheduled_batch = _unfittable_rank(enable_attention_dp=False)

    _run_pad_empty(stub, scheduled_batch)

    assert _recorded_dummy_calls(stub) == []
    assert scheduled_batch.batch_size == 0


def test_pad_empty_batch_no_op_when_no_rank_has_active_requests() -> None:
    stub, scheduled_batch = _unfittable_rank()
    stub.active_requests = []
    stub.expected_num_active_requests = 0

    _run_pad_empty(stub, scheduled_batch)

    assert _recorded_dummy_calls(stub) == []
    assert stub.active_requests == []
    assert scheduled_batch.batch_size == 0


def test_pad_empty_batch_respects_max_num_active_requests():
    # expected_num_active_requests is capped at max_num_active_requests and
    # _pad_attention_dp_dummy_request asserts it bounds len(active_requests),
    # so padding a rank already at the cap would trip that assert next
    # iteration.
    stub, scheduled_batch = _unfittable_rank()
    stub.max_num_active_requests = 1

    _run_pad_empty(stub, scheduled_batch)

    assert _recorded_dummy_calls(stub) == []
    assert scheduled_batch.batch_size == 0


def test_pad_empty_batch_skips_when_dummy_already_active():
    stub, scheduled_batch = _unfittable_rank()
    stub.active_requests.append(
        _make_adp_request(_STATE_GENERATION_IN_PROGRESS, request_id=ATTENTION_DP_DUMMY_REQUEST_ID)
    )

    _run_pad_empty(stub, scheduled_batch)

    assert _recorded_dummy_calls(stub) == []


def test_pad_empty_batch_degrades_when_kv_cache_cannot_afford_dummy():
    stub, scheduled_batch = _unfittable_rank()
    stub.kv_cache_manager.get_num_available_tokens.return_value = 0

    _run_pad_empty(stub, scheduled_batch)

    stub.kv_cache_manager.add_dummy_requests.assert_not_called()
    assert scheduled_batch.batch_size == 0


@pytest.mark.parametrize("error", [OutOfPagesError("no pages"), NoFreeSlotsError("no slots")])
def test_pad_empty_batch_degrades_on_allocation_error(error):
    # A rank-local raise would strand the peers in the collectives that follow.
    stub, scheduled_batch = _unfittable_rank()
    stub.kv_cache_manager.add_dummy_requests.side_effect = error

    _run_pad_empty(stub, scheduled_batch)

    assert scheduled_batch.batch_size == 0
    assert len(stub.active_requests) == 1


@pytest.mark.parametrize("enable_adp_dummy_fixes", [False, True])
def test_pad_empty_batch_dummy_rolled_back_when_fleet_still_cannot_queue(
    enable_adp_dummy_fixes,
):
    # can_queue=False skips the forward, so the usual dummy teardown in
    # _handle_responses is not reached. Rollback must not depend on whether
    # ADP dummy fixes are enabled.
    stub, scheduled_batch = _unfittable_rank(enable_adp_dummy_fixes=enable_adp_dummy_fixes)
    active_request = stub.active_requests[0]
    spec_resource_manager = Mock()
    stub.resource_manager.get_resource_manager.return_value = spec_resource_manager

    _run_pad_empty(stub, scheduled_batch)
    dummy = stub._pending_adp_dummy_request
    assert dummy is not None

    PyExecutor._finalize_adp_dummy_allocation(stub, False)

    assert stub.active_requests == [active_request]
    assert stub._pending_adp_dummy_request is None
    spec_resource_manager.free_resources.assert_called_once_with(dummy)
    stub.kv_cache_manager.free_resources.assert_called_once_with(dummy)


def test_pad_empty_batch_dummy_kept_when_fleet_can_queue():
    # Committed dummies are terminated after the forward by _handle_responses.
    stub, scheduled_batch = _unfittable_rank(enable_adp_dummy_fixes=False)

    _run_pad_empty(stub, scheduled_batch)
    dummy = stub._pending_adp_dummy_request

    PyExecutor._finalize_adp_dummy_allocation(stub, True)

    assert dummy in stub.active_requests
    assert stub._pending_adp_dummy_request is None
    stub.kv_cache_manager.free_resources.assert_not_called()


def test_pad_empty_batch_dummy_is_excluded_from_gen_alloc_revert():
    # The dummy joins after scheduling, so its capacity was never grown.
    stub, scheduled_batch = _unfittable_rank()

    _run_pad_empty(stub, scheduled_batch)

    # A request the scheduler did grow, for contrast.
    real_gen_request = _make_adp_request(_STATE_GENERATION_IN_PROGRESS, request_id=9)
    scheduled_batch.generation_requests.append(real_gen_request)

    stub._is_kv_manager_v2 = True
    stub.enable_joint_kv_cache_reuse = False
    PyExecutor._revert_unexecuted_alloc(stub, scheduled_batch)

    reverted = [c.args[0] for c in stub.kv_cache_manager.revert_allocate_generation.call_args_list]
    assert reverted == [real_gen_request]


def test_revert_gen_alloc_gives_back_both_pools_under_joint_reuse() -> None:
    # The V2 scheduler grows both pools together, so a skipped batch hands both
    # back. Attention DP keeps one unified pool and never reaches this pairing.
    stub = object.__new__(PyExecutor)
    stub.kv_connector_manager = None
    stub.dense_dwdp_manager = None
    stub._is_kv_manager_v2 = True
    stub.kv_cache_manager = Mock()
    stub.draft_kv_cache_manager = Mock()
    stub.enable_joint_kv_cache_reuse = True
    gen_request = _make_adp_request(_STATE_GENERATION_IN_PROGRESS, request_id=9)
    scheduled_batch = ScheduledRequests()
    scheduled_batch.generation_requests.append(gen_request)

    PyExecutor._revert_unexecuted_alloc(
        stub,
        scheduled_batch,
    )

    stub.kv_cache_manager.revert_allocate_generation.assert_called_once_with(gen_request)
    stub.draft_kv_cache_manager.revert_allocate_generation.assert_called_once_with(gen_request)


@pytest.mark.parametrize("capacity_only", [False, True])
@pytest.mark.parametrize("reported", [False, True])
def test_skipped_context_chunk_keeps_pages_a_moving_connector_was_told_about(
    monkeypatch: pytest.MonkeyPatch, reported: bool, capacity_only: bool
) -> None:
    # Shrinking a reported context allocation frees pages the connector still
    # addresses, and a same-length retry would not report their replacements.
    stub = object.__new__(PyExecutor)
    stub.kv_connector_manager = Mock(capacity_only=capacity_only)
    stub._is_kv_manager_v2 = True
    stub.kv_cache_manager = Mock()
    stub.enable_joint_kv_cache_reuse = False
    context_request = _make_adp_request(LlmRequestState.CONTEXT_INIT, request_id=5)
    context_request.py_connector_allocation_reported = reported
    context_request.is_dummy = False
    context_request.context_chunk_size = 4
    scheduled_batch = ScheduledRequests()
    scheduled_batch.append_context_request(context_request)
    assert scheduled_batch.context_requests == [context_request]
    # A KV-moving connector finishes the skipped forward's loads on the current stream.
    monkeypatch.setattr(torch.cuda, "current_stream", Mock)

    PyExecutor._revert_unexecuted_alloc(stub, scheduled_batch)

    if reported and not capacity_only:
        stub.kv_cache_manager.keep_context_allocation.assert_called_once_with(context_request)
        stub.kv_cache_manager.revert_unexecuted_context_chunk.assert_not_called()
    else:
        stub.kv_cache_manager.revert_unexecuted_context_chunk.assert_called_once_with(
            context_request
        )
        stub.kv_cache_manager.keep_context_allocation.assert_not_called()


def test_reset_prefix_cache_clears_target_and_draft_reuse_trees():
    stub = object.__new__(PyExecutor)
    stub.kv_connector_manager = None
    stub.dense_dwdp_manager = None
    stub.kv_cache_manager = Mock()
    stub.draft_kv_cache_manager = Mock()
    stub.enable_joint_kv_cache_reuse = True

    stub.reset_prefix_cache()

    stub.kv_cache_manager.reset_reuse_state.assert_called_once_with()
    stub.draft_kv_cache_manager.reset_reuse_state.assert_called_once_with()


@pytest.mark.parametrize("failure_stage", ["native_clear", "conversation_clear", "flush"])
def test_reset_prefix_cache_preserves_routes_only_if_native_clear_fails(failure_stage):
    from tensorrt_llm._torch.pyexecutor.kv_cache_events import StreamingKVCacheEventManager
    from tensorrt_llm._torch.route_capture import RouteCapture

    manager = make_host_cache_manager()
    manager.impl = Mock()
    manager.event_manager = None
    manager.conversation_manager = Mock()
    manager._sharing = None
    if failure_stage == "native_clear":
        failing_step = manager.impl.clear_reusable_blocks
    elif failure_stage == "conversation_clear":
        failing_step = manager.conversation_manager.clear
    else:
        manager.event_manager = Mock(spec=StreamingKVCacheEventManager)
        manager.flush_iteration_events = Mock()
        failing_step = manager.flush_iteration_events
    failing_step.side_effect = RuntimeError("reset failed")
    route_capture = RouteCapture(rank=0)
    route_capture._shared[1] = torch.ones((1, 1), dtype=torch.int16)
    stub = object.__new__(PyExecutor)
    stub.kv_connector_manager = None
    stub.dense_dwdp_manager = None
    stub.kv_cache_manager = manager
    stub.enable_joint_kv_cache_reuse = False
    stub.model_engine = types.SimpleNamespace(route_capture=route_capture)

    with pytest.raises(RuntimeError, match="reset failed"):
        PyExecutor.reset_prefix_cache(stub)

    manager.impl.clear_reusable_blocks.assert_called_once()
    assert bool(route_capture._shared) == (failure_stage == "native_clear")


def test_recompute_active_requests_preserves_routes_and_keeps_open_requests_stale():
    from tensorrt_llm._torch.route_capture import RouteCapture

    manager = make_host_cache_manager()
    manager.impl = Mock()
    manager.event_manager = None
    manager.conversation_manager = Mock()
    manager._sharing = None
    manager.kv_cache_map = {1: Mock(), 2: Mock()}

    route_capture = RouteCapture(rank=0)
    route_capture._set_shared_cap(64)
    prompt = [10, 11, 12, 13]
    for rid, val in ((1, 1), (2, 2)):
        route_capture._store[rid] = {
            p: torch.full((2, 2), val * 10 + p, dtype=torch.int16) for p in range(4)
        }
        route_capture._req_toks[rid] = list(prompt)
        route_capture._req_plen[rid] = 4
    route_capture._incremental_populate()
    assert len(route_capture._shared) == 4

    recomputed = make_llm_request_stub(request_id=1)
    recomputed.py_request_id = 1
    recomputed.py_request_resources_released = False
    recomputed.is_context_only_request = False
    recomputed.reset_for_recompute = Mock()

    transfer_bound = make_llm_request_stub(request_id=2)
    transfer_bound.py_request_id = 2
    transfer_bound.py_request_resources_released = False
    transfer_bound.is_context_only_request = False

    def _free_resources(req):
        manager.kv_cache_map.pop(req.py_request_id, None)

    stub = object.__new__(PyExecutor)
    stub.dist = types.SimpleNamespace(pp_size=1)
    stub.is_encoder_decoder = False
    stub.previous_batch = None
    stub.kv_connector_manager = None
    stub.dense_dwdp_manager = None
    stub.enable_attention_dp = False
    stub.enable_joint_kv_cache_reuse = False
    stub.kv_cache_manager = manager
    stub.sampler = Mock()
    stub.resource_manager = types.SimpleNamespace(free_resources=_free_resources)
    stub._prefetched_request_ids = set()
    stub._disagg_coordinator = Mock()
    stub.model_engine = types.SimpleNamespace(route_capture=route_capture, model=None)
    stub.draft_model_engine = None
    stub.active_requests = [recomputed, transfer_bound]
    stub._is_disagg_transfer_bound = lambda req: req is transfer_bound

    PyExecutor.recompute_active_requests(stub)

    recomputed.reset_for_recompute.assert_called_once()
    assert not route_capture._shared
    # Recomputed request (1) preserves its captured history for routed_experts
    # and is NOT marked stale; untouched open request (2) remains stale.
    assert set(route_capture._store[1]) == {0, 1, 2, 3}
    assert 1 in route_capture._recompute_shared
    assert 1 not in route_capture._stale_rids
    assert route_capture._stale_rids == {2}

    # Neither stale request (2) nor recomputed request (1) re-publishes
    # pre-reset routes before replay.
    route_capture._incremental_populate()
    assert not route_capture._shared

    # On replay, request (1) publishes fresh post-reset routes to _shared while
    # keeping its original pre-reset routes in _store for already-routed tokens.
    replay_prompt = prompt + [14]
    replay_req = types.SimpleNamespace(
        py_request_id=1,
        is_dummy=False,
        py_prompt_len=len(replay_prompt),
        prepopulated_prompt_len=0,
        context_current_position=0,
        context_chunk_size=len(replay_prompt),
        get_tokens=lambda beam: list(replay_prompt),
    )
    route_capture.prepare(
        types.SimpleNamespace(context_requests=[replay_req], generation_requests=[]),
        32,
    )
    route_capture.commit(
        torch.stack([torch.full((2, 2), 90 + p, dtype=torch.int32) for p in range(5)]),
        route_capture._layout,
    )
    route_capture._incremental_populate()
    hashes = route_capture._hashes_for(1, replay_prompt, 5)
    assert len(route_capture._shared) == 5
    for p, h in enumerate(hashes):
        assert torch.equal(route_capture._shared[h], torch.full((2, 2), 90 + p, dtype=torch.int16))
    assembled = route_capture.assemble(1)
    assert assembled is not None and assembled.shape == (5, 2, 2)
    for p in range(4):
        assert torch.equal(assembled[p], torch.full((2, 2), 10 + p, dtype=torch.int16))
    assert torch.equal(assembled[4], torch.full((2, 2), 94, dtype=torch.int16))

    # A subsequent terminal teardown frees the preserved route history even if
    # execution resources were already released during recompute.
    PyExecutor._free_request_resources(stub, recomputed)
    assert 1 not in route_capture._store
    assert 1 not in route_capture._recompute_shared


@pytest.mark.parametrize("estimating", [False, True])
def test_sleep_routes_native_kv_memory_around_runtime_vmm(monkeypatch, estimating):
    from tensorrt_llm._torch import virtual_memory
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType, SleepConfig

    stub = object.__new__(PyExecutor)
    stub._is_kv_manager_v2 = True
    stub._sleeping_memory_tags = set()
    stub.llm_args = types.SimpleNamespace(
        sleep_config=SleepConfig(restore_modes={ExecutorMemoryType.KV_CACHE: "CPU"})
    )
    main = Mock(spec=KVCacheManagerV2, is_estimating_kv_cache=False)
    draft = Mock(spec=KVCacheManagerV2, is_estimating_kv_cache=estimating)
    # Aliased managers are released once.
    managers = {"main": main, "alias": main, "draft": draft, "spec": Mock()}
    stub.resource_manager = types.SimpleNamespace(resource_managers=managers)
    runner = Mock()
    runner.retiring_padding_ids.side_effect = lambda _, manager: {7} if manager is main else set()
    stub.draft_model_engine = stub.model_engine = types.SimpleNamespace(cuda_graph_runner=runner)
    events = []
    for manager in (main, draft):
        manager.release_memory.side_effect = lambda _: events.append("native_release")
        manager.materialize_memory.side_effect = lambda: events.append("native_materialize")
    runtime = Mock()
    runtime.release_with_tag.side_effect = lambda _: events.append("runtime_release") or 1
    runtime.materialize_with_tag.side_effect = lambda _: events.append("runtime_materialize") or 1
    monkeypatch.setattr(virtual_memory, "get_virtual_memory_manager", lambda: runtime)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    tags = [ExecutorMemoryType.KV_CACHE]

    stub.validate_sleep_config(tags)
    stub.validate_memory_release(tags)
    for manager in (main, draft):
        manager.validate_sleep_config.assert_called_once_with(virtual_memory.RestoreMode.CPU)
        manager.validate_memory_release.assert_called_once_with(
            virtual_memory.RestoreMode.CPU, retiring_padding_ids={7} if manager is main else set()
        )
    assert runner.retiring_padding_ids.call_count == 2  # one visit per manager, despite the aliases
    virtual_memory.release_with_tag(*tags, resource=stub)
    virtual_memory.materialize_with_tag(*tags, resource=stub)

    # Native pools are released before, and restored after, the tagged runtime allocations.
    assert events == [
        "native_release",
        "native_release",
        "runtime_release",
        "runtime_materialize",
        "native_materialize",
        "native_materialize",
    ]
    assert not stub._sleeping_memory_tags


@pytest.mark.parametrize("main_is_v2", [False, True])
@pytest.mark.parametrize("hybrid", [False, True])
def test_mixed_kv_managers_reject_kv_sleep_but_allow_weight_sleep(
    main_is_v2: bool, hybrid: bool
) -> None:
    """Neither target/draft ordering can bypass the mixed-manager safety check."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        CppMambaHybridCacheManager,
    )
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

    executor = object.__new__(PyExecutor)
    executor._is_kv_manager_v2 = main_is_v2
    legacy_class = CppMambaHybridCacheManager if hybrid else KVCacheManager
    classes = [KVCacheManagerV2, legacy_class] if main_is_v2 else [legacy_class, KVCacheManagerV2]
    executor.resource_manager = types.SimpleNamespace(
        resource_managers={name: Mock(spec=cls) for name, cls in zip(("main", "draft"), classes)}
    )
    executor.validate_sleep_tags([ExecutorMemoryType.MODEL_ENGINE_MAIN])
    with pytest.raises(ValueError, match="mixed V1/V2"):
        executor.validate_sleep_tags([ExecutorMemoryType.KV_CACHE])


def test_native_hybrid_manager_is_not_misclassified_as_v1() -> None:
    """Common Mamba inheritance does not make a native V2 manager a V1 resource."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        MambaHybridCacheManagerV2,
    )
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

    executor = object.__new__(PyExecutor)
    executor.resource_manager = types.SimpleNamespace(
        resource_managers={"main": Mock(spec=MambaHybridCacheManagerV2)}
    )
    executor.kv_cache_transceiver = None
    executor.kv_connector_manager = None
    executor.validate_sleep_tags([ExecutorMemoryType.KV_CACHE])


@pytest.mark.parametrize("family", ["minimax", "kimi", "glm"])
@pytest.mark.parametrize("mode", ["NONE", "CPU"])
def test_kv_sleep_preflight_for_sparse_offload_and_kda_mtp_replay(family: str, mode: str) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.glm_kpool.cache_manager import (
        Glm5NextCacheManager,
    )
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.cache_manager import (
        MiniMaxM3KVCacheManagerV2,
    )
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (
        KDAMtpReplayState,
        KDAReplayState,
        KimiK3HybridCacheManager,
    )
    from tensorrt_llm._torch.virtual_memory import RestoreMode
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType, SleepConfig

    if family == "minimax":
        manager = object.__new__(MiniMaxM3KVCacheManagerV2)
        manager._index_v_buffers = {}
        manager._enable_kv_cache_offload = True
        reason = "MiniMax-M3 sparse KV offload"
    else:
        manager = object.__new__(
            KimiK3HybridCacheManager if family == "kimi" else Glm5NextCacheManager
        )
        manager._kda_mtp_replay = True
        manager._kda_replay = KDAMtpReplayState(2)
        reason = "KDA MTP replay"

    kv = ExecutorMemoryType.KV_CACHE
    executor = object.__new__(PyExecutor)
    restore_mode = RestoreMode[mode]
    executor.llm_args = types.SimpleNamespace(
        sleep_config=SleepConfig(restore_modes={kv: restore_mode})
    )
    executor.resource_manager = types.SimpleNamespace(resource_managers={"main": manager})
    executor.validate_sleep_config([ExecutorMemoryType.MODEL_WEIGHTS_MAIN])
    with pytest.raises(ValueError, match=reason):
        executor.validate_sleep_config([ExecutorMemoryType.MODEL_WEIGHTS_MAIN, kv])

    # Even a direct release must reject before accessing or mutating native storage.
    manager._sleep_restore_mode = None
    with pytest.raises(ValueError, match=reason):
        manager.release_memory(restore_mode)
    assert manager._sleep_restore_mode is None

    if isinstance(manager, MiniMaxM3KVCacheManagerV2):
        manager._enable_kv_cache_offload = False
    else:
        # The model requested MTP replay but the manager selected ordinary KDA replay.
        manager._kda_replay = KDAReplayState(2)
    manager.validate_sleep_config(RestoreMode.NONE)


def test_sleep_validation_collects_errors_from_all_unique_managers() -> None:
    """Preflight reports every manager error, including retained estimators, once."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType, SleepConfig

    executor = object.__new__(PyExecutor)
    executor._is_kv_manager_v2 = True
    executor.llm_args = types.SimpleNamespace(sleep_config=SleepConfig())
    managers = {
        name: Mock(spec=KVCacheManagerV2, is_estimating_kv_cache=name == "estimate")
        for name in ("main", "draft", "estimate")
    }
    for name, manager in managers.items():
        manager.validate_sleep_config.side_effect = ValueError(f"{name} rejected")
    executor.resource_manager = types.SimpleNamespace(
        resource_managers={**managers, "main_alias": managers["main"]}
    )

    with pytest.raises(ValueError) as caught:
        executor.validate_sleep_config([ExecutorMemoryType.KV_CACHE])

    assert str(caught.value) == (
        "Invalid sleep configuration: main rejected; draft rejected; estimate rejected"
    )
    mode = executor.llm_args.sleep_config.restore_modes[ExecutorMemoryType.KV_CACHE]
    for manager in managers.values():
        manager.validate_sleep_config.assert_called_once_with(mode)
        manager.release_memory.assert_not_called()


@pytest.mark.parametrize("validation", ["validate_sleep_config", "validate_memory_release"])
def test_estimation_manager_cannot_bypass_sleep_preflight(validation):
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType, SleepConfig

    executor = object.__new__(PyExecutor)
    executor._is_kv_manager_v2 = True
    executor.llm_args = types.SimpleNamespace(sleep_config=SleepConfig())
    manager = Mock(spec=KVCacheManagerV2, is_estimating_kv_cache=True)
    executor.resource_manager = types.SimpleNamespace(resource_managers={"estimate": manager})
    getattr(manager, validation).side_effect = ValueError("capacity or ownership check failed")
    with pytest.raises(ValueError, match="capacity or ownership check failed"):
        getattr(executor, validation)([ExecutorMemoryType.KV_CACHE])
    manager.release_memory.assert_not_called()


@pytest.mark.parametrize("rollback_fails", [False, True])
@pytest.mark.parametrize("mode", ["CPU", "NONE"])
def test_native_release_abort_restores_earlier_resources(monkeypatch, rollback_fails, mode):
    from tensorrt_llm._torch import virtual_memory
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType, SleepConfig

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    executor = object.__new__(PyExecutor)
    executor._is_kv_manager_v2 = True
    executor._sleeping_memory_tags = {ExecutorMemoryType.MODEL_ENGINE_MAIN}
    executor.llm_args = types.SimpleNamespace(
        sleep_config=SleepConfig(restore_modes={ExecutorMemoryType.KV_CACHE: mode})
    )
    main = Mock(spec=KVCacheManagerV2, is_estimating_kv_cache=False)
    draft = Mock(spec=KVCacheManagerV2, is_estimating_kv_cache=False)
    executor.resource_manager = types.SimpleNamespace(
        resource_managers={"main": main, "draft": draft}
    )
    executor._pp_rebalance_drain_iters = 3
    draft.release_memory.side_effect = virtual_memory.MemoryReleaseAbortedError("release recovered")
    if rollback_fails:
        main.materialize_memory.side_effect = RuntimeError("restore failed")
    runtime = Mock()
    monkeypatch.setattr(virtual_memory, "get_virtual_memory_manager", lambda: runtime)

    with pytest.raises(RuntimeError) as caught:
        virtual_memory.release_with_tag(ExecutorMemoryType.KV_CACHE, resource=executor)

    main.materialize_memory.assert_called_once_with()
    runtime.release_with_tag.assert_not_called()
    assert isinstance(caught.value, virtual_memory.MemoryReleaseAbortedError) != rollback_fails
    assert (ExecutorMemoryType.KV_CACHE in executor._sleeping_memory_tags) == rollback_fails
    assert ExecutorMemoryType.MODEL_ENGINE_MAIN in executor._sleeping_memory_tags
    assert executor._pp_rebalance_drain_iters == 3
    if isinstance(caught.value, virtual_memory.MemoryReleaseAbortedError):
        assert caught.value.reuse_state_changed


def test_native_release_wires_route_reset_to_main_manager_only(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType, SleepConfig

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    executor = object.__new__(PyExecutor)
    executor._is_kv_manager_v2 = True
    executor._sleeping_memory_tags = set()
    executor.llm_args = types.SimpleNamespace(sleep_config=SleepConfig())
    main = Mock(spec=KVCacheManagerV2)
    draft = Mock(spec=KVCacheManagerV2)
    executor.kv_cache_manager = main
    executor.resource_manager = types.SimpleNamespace(
        resource_managers={"main": main, "draft": draft}
    )
    routes = Mock()
    executor.model_engine = types.SimpleNamespace(route_capture=routes)

    executor.release_memory((ExecutorMemoryType.KV_CACHE,))

    mode = executor.llm_args.sleep_config.restore_modes[ExecutorMemoryType.KV_CACHE]
    main.release_memory.assert_called_once_with(mode, on_cleared=routes.clear_shared)
    draft.release_memory.assert_called_once_with(mode)


@pytest.mark.parametrize("mode", ["NONE", "MEMSET", "CPU", "PINNED"])
@pytest.mark.parametrize("outcome", ["wake", "recovered_release", "failed_release"])
def test_sleep_recreates_internal_caches_in_order(
    monkeypatch: pytest.MonkeyPatch, mode: str, outcome: str
) -> None:
    """Exercise executor ordering with native storage and GPU calls isolated."""
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.virtual_memory import MemoryReleaseAbortedError
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType, SleepConfig

    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("sync"))
    executor = object.__new__(PyExecutor)
    executor._sleeping_memory_tags = set()
    executor.llm_args = types.SimpleNamespace(
        sleep_config=SleepConfig(restore_modes={ExecutorMemoryType.KV_CACHE: mode})
    )
    manager = Mock(spec=KVCacheManagerV2)
    manager.release_guard_page_for_sleep.side_effect = lambda: (
        events.append("guard_release") or True
    )
    manager.restore_guard_page_after_sleep.side_effect = lambda: events.append("guard_restore")
    manager.materialize_memory.side_effect = lambda: events.append("native_restore")
    runner = Mock(spec=CUDAGraphRunner)
    variants = ((0, 0), (2, 0), (2, 1))
    runner.release_padding_dummies.side_effect = lambda _: (
        events.append("dummy_release") or variants
    )
    runner.restore_padding_dummies.side_effect = lambda *_: events.append("dummy_restore")
    executor.model_engine = types.SimpleNamespace(cuda_graph_runner=runner)
    executor.draft_model_engine = executor.model_engine
    executor.resource_manager = types.SimpleNamespace(resource_managers={"main": manager})

    def release(_mode: object) -> None:
        events.append("native_release")
        if outcome == "recovered_release":
            raise MemoryReleaseAbortedError("recovered")
        if outcome == "failed_release":
            raise RuntimeError("native failure")

    manager.release_memory.side_effect = release
    tags = (ExecutorMemoryType.KV_CACHE,)
    if outcome == "wake":
        executor.release_memory(tags)
        executor.release_memory(tags)
        executor.materialize_memory(tags)
        executor.materialize_memory(tags)
    else:
        with pytest.raises(RuntimeError):
            executor.release_memory(tags)

    expected = ["sync", "dummy_release", "guard_release", "native_release"]
    if outcome == "wake":
        expected.append("native_restore")
    if outcome != "failed_release":
        expected += ["guard_restore", "dummy_restore", "sync"]
        runner.restore_padding_dummies.assert_called_once_with(executor.resource_manager, variants)
    else:
        runner.restore_padding_dummies.assert_not_called()
    assert events == expected
    assert bool(executor._sleeping_memory_tags) == (outcome == "failed_release")


@pytest.mark.parametrize("failure", ["guard", "dummy"])
def test_internal_cache_rebuild_failure_does_not_complete_wake(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Rank completion remains unavailable when an internal resource is missing."""
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    executor = object.__new__(PyExecutor)
    executor._sleeping_memory_tags = {ExecutorMemoryType.KV_CACHE}
    manager = Mock(spec=KVCacheManagerV2)
    runner = Mock(spec=CUDAGraphRunner)
    executor.resource_manager = types.SimpleNamespace(resource_managers={"main": manager})
    executor._sleep_guard_managers = [manager]
    executor._sleep_padding_dummies = [(runner, ((0, 0),))]
    target = (
        manager.restore_guard_page_after_sleep
        if failure == "guard"
        else runner.restore_padding_dummies
    )
    target.side_effect = RuntimeError("rebuild failed")
    with pytest.raises(RuntimeError, match="rebuild failed"):
        executor.materialize_memory((ExecutorMemoryType.KV_CACHE,))
    assert executor._sleeping_memory_tags == {ExecutorMemoryType.KV_CACHE}
    assert executor._sleep_padding_dummies
    manager.materialize_memory.assert_called_once()


@pytest.mark.parametrize("kv_first", [False, True])
def test_sleep_rebuild_waits_for_all_tagged_dependencies(
    monkeypatch: pytest.MonkeyPatch, kv_first: bool
) -> None:
    """Padding may use speculative buffers outside the KV tag."""
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    executor = object.__new__(PyExecutor)
    kv = ExecutorMemoryType.KV_CACHE
    engine = ExecutorMemoryType.MODEL_ENGINE_MAIN
    executor._sleeping_memory_tags = {kv, engine}
    manager = Mock(spec=KVCacheManagerV2)
    runner = Mock(spec=CUDAGraphRunner)
    executor.resource_manager = types.SimpleNamespace(resource_managers={"main": manager})
    executor._sleep_guard_managers = [manager]
    executor._sleep_padding_dummies = [(runner, ((0, 0),))]
    first, last = (kv, engine) if kv_first else (engine, kv)
    executor.materialize_memory((first,))
    assert executor._sleeping_memory_tags == {last}
    runner.restore_padding_dummies.assert_not_called()
    manager.restore_guard_page_after_sleep.assert_not_called()
    executor.materialize_memory((last,))
    manager.materialize_memory.assert_called_once()
    runner.restore_padding_dummies.assert_called_once()
    assert not executor._sleeping_memory_tags


class TestPendingTransferResponseFlush:
    def test_rank_local_fatal_error_does_not_issue_adp_response_gather(self) -> None:
        """A lone fatal rank must fail locally rather than desynchronize TP."""
        executor = object.__new__(PyExecutor)
        executor.kv_connector_manager = None
        executor.dense_dwdp_manager = None
        executor._error_budget = Mock()
        executor._error_budget.consume.return_value = True
        executor._error_budget.budget = 0.0
        executor._fatal_error = None
        executor.is_shutdown = False
        executor.enable_attention_dp = True
        executor.dist = Mock(world_size=2)
        executor.waiting_queue = []
        executor.executor_request_queue = Mock()
        executor.executor_request_queue.get_request_queue.return_value.empty.return_value = True
        executor.gather_all_responses = False
        executor.active_requests = []
        executor._pending_transfer_responses = []
        executor._enqueue_responses = Mock()
        executor._terminate_request = Mock()

        with pytest.raises(RuntimeError, match="Fatal error: local failure"):
            PyExecutor._handle_errors(
                executor,
                "local failure",
            )

        executor._enqueue_responses.assert_not_called()
        executor.executor_request_queue.enqueue_shutdown_request.assert_called_once_with()

    def test_adp_flush_participates_with_an_empty_response_list(self) -> None:
        """Ranks without an error still join the synchronized response gather."""
        executor = object.__new__(PyExecutor)
        executor.kv_connector_manager = None
        executor.dense_dwdp_manager = None
        executor._pending_transfer_responses = []
        executor._pending_response_terminations = []
        executor.enable_attention_dp = True
        executor._enqueue_responses = Mock()

        executor._flush_pending_transfer_responses()

        executor._enqueue_responses.assert_called_once_with([])

    def test_flush_delivers_and_clears_buffered_responses(self) -> None:
        executor = object.__new__(PyExecutor)
        executor.kv_connector_manager = None
        executor.dense_dwdp_manager = None
        responses = [(7, Mock())]
        executor._pending_transfer_responses = responses
        executor._pending_response_terminations = []
        executor.enable_attention_dp = False
        executor._enqueue_responses = Mock()

        executor._flush_pending_transfer_responses()

        executor._enqueue_responses.assert_called_once_with(responses)
        assert executor._pending_transfer_responses == []

    def test_rank_zero_keeps_result_queue_until_buffered_error_flushes(self) -> None:
        """A queued client receives a rank-0 ADP error before cleanup."""
        executor = object.__new__(PyExecutor)
        executor.kv_connector_manager = None
        executor.dense_dwdp_manager = None
        request_id = 7
        response = LlmResponse(request_id=request_id)
        response.request_id = request_id
        response.client_id = 42
        response.error_msg = "transfer failed"
        result_queue = Mock()
        executor._pending_transfer_responses = [(request_id, response)]
        request = types.SimpleNamespace(py_request_id=request_id)
        executor._pending_response_terminations = [request]
        executor.enable_attention_dp = False
        executor.gather_all_responses = False
        executor.dist = Mock(rank=0)
        executor.dist.mapping.tp_group = [0]
        executor._response_channel = ResponseChannel()
        executor._response_channel.register([request_id], result_queue)
        executor._terminate_request = Mock(
            side_effect=lambda _: executor._response_channel.result_wait_queues.pop(request_id)
        )

        executor._flush_pending_transfer_responses()

        result_queue.put_response.remote.assert_called_once_with(42, response)
        assert request_id not in executor._response_channel.result_wait_queues
        executor._terminate_request.assert_called_once_with(request)

    @staticmethod
    def _make_executor_loop_stub() -> PyExecutor:
        executor = object.__new__(PyExecutor)
        executor.kv_connector_manager = None
        executor.dense_dwdp_manager = None
        executor.enable_attention_dp = False
        executor.device_id = 0
        profiler = MagicMock()
        profiler.__enter__.return_value = Mock()
        executor._profiler = Mock(return_value=profiler)
        executor.hang_detector = MagicMock()
        executor.enable_iter_perf_stats = False
        executor._resource_governor_enabled = False
        executor._is_kv_manager_v2 = False
        executor._mm_encoder_item_scheduling_enabled = False
        executor.is_benchmark_disagg = False
        executor.previous_batch = None
        executor.enable_kv_cache_events = False
        executor._flush_pending_transfer_responses = Mock()
        executor._packed_sync_enabled = False
        executor._stage_timing = False
        return executor

    @staticmethod
    def _patch_executor_loop_cuda(monkeypatch):
        monkeypatch.setattr(
            "tensorrt_llm._torch.pyexecutor.py_executor.torch.cuda.set_device",
            Mock(),
        )
        monkeypatch.setattr(
            "tensorrt_llm._torch.pyexecutor.py_executor.cudart.cudaSetDevice",
            Mock(),
        )
        monkeypatch.setattr(
            "tensorrt_llm._torch.pyexecutor.py_executor.CUASSERT",
            Mock(),
        )

    def test_flushes_before_clean_scheduler_shutdown(self, monkeypatch):
        """A response buffered before scheduling must survive a clean exit."""
        executor = self._make_executor_loop_stub()
        executor._prepare_and_schedule_batch = Mock(return_value=(None, None))
        self._patch_executor_loop_cuda(monkeypatch)

        PyExecutor._executor_loop(executor)

        executor._flush_pending_transfer_responses.assert_called_once_with()

    def test_flushes_before_benchmark_retry(self, monkeypatch):
        """The synchronized benchmark retry path must not strand a response."""
        executor = self._make_executor_loop_stub()
        scheduled_batch = types.SimpleNamespace(generation_requests=[])
        executor._prepare_and_schedule_batch = Mock(
            side_effect=[(scheduled_batch, None), (None, None)]
        )
        executor._check_benchmark_disagg_gate = Mock(return_value=(False, True))
        executor._finalize_adp_dummy_allocation = Mock()
        self._patch_executor_loop_cuda(monkeypatch)

        PyExecutor._executor_loop(executor)

        # Once for the retry pass and once for the following clean exit.
        assert executor._flush_pending_transfer_responses.call_count == 2

    def test_idle_pass_has_one_flush(self, monkeypatch):
        """An idle pass must not pay an additional response gather."""
        executor = self._make_executor_loop_stub()
        scheduled_batch = types.SimpleNamespace(
            encoder_requests=[], paused_requests=[], generation_requests=[]
        )
        executor._prepare_and_schedule_batch = Mock(
            side_effect=[(scheduled_batch, None), (None, None)]
        )
        executor._check_benchmark_disagg_gate = Mock(return_value=(True, False))
        executor._terminate_requests = Mock()
        executor._pause_requests = Mock()
        executor._can_queue = Mock(return_value=(False, None))
        executor.kv_connector_manager = None
        executor._revert_unexecuted_alloc = Mock()
        executor._finalize_adp_dummy_allocation = Mock()
        executor.kv_cache_transceiver = None
        executor._kv_connector_terminate_requests = Mock()
        executor._flush_iter_stats_synced = Mock()
        executor.iter_counter = 0
        self._patch_executor_loop_cuda(monkeypatch)

        PyExecutor._executor_loop(executor)

        # One completed idle pass plus the clean-exit drain, not two flushes
        # during the idle pass itself.
        assert executor._flush_pending_transfer_responses.call_count == 2

    def test_overlap_flushes_before_clean_scheduler_shutdown(self, monkeypatch):
        """The overlap loop must not drop a buffered response on clean exit."""
        executor = self._make_executor_loop_stub()
        executor._can_pause_for_rebalance = Mock(return_value=False)
        executor._wait_for_model_engine_input_copy = Mock()
        executor._prepare_and_schedule_batch = Mock(return_value=(None, None))
        self._patch_executor_loop_cuda(monkeypatch)

        PyExecutor._executor_loop_overlap(executor)

        executor._flush_pending_transfer_responses.assert_called_once_with()

    def test_overlap_flushes_before_benchmark_retry(self, monkeypatch):
        """The overlap retry path must not strand a buffered response."""
        executor = self._make_executor_loop_stub()
        scheduled_batch = types.SimpleNamespace(generation_requests=[])
        executor._can_pause_for_rebalance = Mock(return_value=False)
        executor._wait_for_model_engine_input_copy = Mock()
        executor._prepare_and_schedule_batch = Mock(
            side_effect=[(scheduled_batch, None), (None, None)]
        )
        executor._check_benchmark_disagg_gate = Mock(return_value=(False, True))
        executor._finalize_adp_dummy_allocation = Mock()
        self._patch_executor_loop_cuda(monkeypatch)

        PyExecutor._executor_loop_overlap(executor)

        # Once for the retry pass and once for the following clean exit.
        assert executor._flush_pending_transfer_responses.call_count == 2


class TestOneModelMTPDraftTokenScheduling:
    """Regression tests for the one-model MTP over-scheduling bug (#16101).

    One-model MTP (``mtp_eagle_one_model``) has no separate drafter, so
    ``get_spec_drafter()`` returns None and the ``if self.drafter is not None``
    draft-token normalization block in ``_prepare_and_schedule_batch`` is
    skipped. Without the ``elif`` fallback that mirrors it, generation requests
    keep ``num_draft_tokens == 0`` and the C++ micro-batch scheduler
    under-reserves each gen request (it budgets ``beam_width +
    getNumDraftTokens()``). Under chunked prefill + overlap scheduler the
    forward then builds a uniform ``1 + runtime_draft_len`` per gen request and
    overshoots ``max_num_tokens`` (``total_num_tokens > max_num_tokens``).

    The fix populates both the Python and C++ draft-token representations on
    every in-progress generation request so both schedulers reserve the
    correct token budget. This test drives ``_prepare_and_schedule_batch`` for
    a one-model-MTP executor and asserts generation requests get the full
    draft-token budget while context requests are left untouched.

    The Python-side fill is placeholder-only: with the overlap scheduler
    disabled, ``DecoderInputPreparer._pack_extend_requests`` sources a generation request's draft
    tokens from ``py_draft_tokens``, which the one-model spec sampler wrote at
    the end of the previous iteration. Overwriting a populated list here would
    feed zeros to the target model and collapse the acceptance rate.

    NOTE: Like ``test_fetch_called_once_even_in_benchmark_disagg`` in
    ``test_benchmark_disagg.py``, this uses ``object.__new__(PyExecutor)`` to
    bypass ``__init__`` and sets internal attributes by hand. Real
    ``LlmRequest`` objects (not Mocks) are used so ``draft_tokens = [0] * N``
    actually updates the C++-backed ``num_draft_tokens`` count.
    """

    MAX_TOTAL_DRAFT_TOKENS = 3

    @staticmethod
    def _make_llm_request(request_id: int, state: LlmRequestState) -> LlmRequest:
        """Build a real LlmRequest in the given state (mirrors the helper in
        test_py_scheduler.py::make_generation_request)."""
        req = LlmRequest(
            request_id=request_id,
            max_new_tokens=10,
            input_tokens=list(range(10)),
            sampling_config=SamplingConfig(1),
            is_streaming=False,
            draft_tokens=None,
        )
        req.state = state
        return req

    @classmethod
    def _make_one_model_mtp_executor(
        cls,
        active_requests: list[LlmRequest],
        use_rejection_sampling: bool = False,
    ) -> PyExecutor:
        """Construct a partially-initialised one-model-MTP PyExecutor.

        drafter is None (one-model MTP has no separate drafter) and
        model_engine.is_spec_decode is True, so _prepare_and_schedule_batch
        takes the elif draft-token normalization branch. kv_cache_transceiver
        is None to keep the test hermetic (skips the disagg blocks).
        enable_attention_dp is False so _pad_empty_attention_dp_batch returns
        immediately instead of padding a batch this test does not exercise.
        """
        ex = object.__new__(PyExecutor)
        ex.kv_connector_manager = None
        ex.dense_dwdp_manager = None
        ex.drafter = None
        ex.max_total_draft_tokens = cls.MAX_TOTAL_DRAFT_TOKENS
        spec_config = MTPDecodingConfig(
            max_draft_len=cls.MAX_TOTAL_DRAFT_TOKENS,
            use_rejection_sampling=use_rejection_sampling,
            draft_len_schedule={1: cls.MAX_TOTAL_DRAFT_TOKENS},
        )
        ex.model_engine = Mock(
            is_spec_decode=True,
            spec_config=spec_config,
            max_draft_len=cls.MAX_TOTAL_DRAFT_TOKENS,
            max_total_draft_tokens=cls.MAX_TOTAL_DRAFT_TOKENS,
        )
        ex.kv_cache_transceiver = None
        ex.is_shutdown = False
        ex.enable_iter_perf_stats = False
        ex.enable_attention_dp = False
        ex.speculation_permanently_disabled = False
        ex.active_requests = active_requests
        ex._packed_sync_enabled = False
        ex._stage_timing = False
        ex.waiting_queue = []
        ex.canceled_req_ids = []

        ex._fetch_and_activate_new_requests = Mock(return_value=[])
        ex._pad_attention_dp_dummy_request = Mock()
        ex._prefetch_for_context_requests = Mock()
        ex._schedule = Mock(return_value=(ScheduledRequests(), [], 0))
        return ex

    def test_one_model_mtp_populates_draft_tokens_for_scheduling(self):
        """The draft-token normalization must cover BOTH aggregated and
        disaggregated serving in one shot.

        The fix's state filter is {GENERATION_IN_PROGRESS,
        DISAGG_GENERATION_INIT}, mirroring the drafter normalization, so a
        single fix covers the aggregated decode path (GENERATION_IN_PROGRESS)
        and the disagg decode-worker path (DISAGG_GENERATION_INIT). Context
        requests (CONTEXT_INIT) are not generation requests and must be left
        untouched.
        """
        gen = self._make_llm_request(0, LlmRequestState.GENERATION_IN_PROGRESS)
        disagg_gen = self._make_llm_request(1, LlmRequestState.DISAGG_GENERATION_INIT)
        ctx = self._make_llm_request(2, LlmRequestState.CONTEXT_INIT)

        # Precondition: no draft tokens reserved yet on either gen request.
        assert gen.num_draft_tokens == 0
        assert disagg_gen.num_draft_tokens == 0
        assert gen.py_draft_tokens == []
        assert disagg_gen.py_draft_tokens == []

        ex = self._make_one_model_mtp_executor([gen, disagg_gen, ctx])
        scheduled_batch, _ = ex._prepare_and_schedule_batch()

        assert scheduled_batch is not None
        # Aggregated case: in-progress generation request is normalized to the
        # full draft-token budget so the micro-batch scheduler reserves
        # beam + max_total_draft_tokens.
        assert gen.num_draft_tokens == self.MAX_TOTAL_DRAFT_TOKENS
        assert gen.py_draft_tokens == [0] * self.MAX_TOTAL_DRAFT_TOKENS
        # Disaggregated case: decode-worker request awaiting KV also normalized.
        assert disagg_gen.num_draft_tokens == self.MAX_TOTAL_DRAFT_TOKENS
        assert disagg_gen.py_draft_tokens == [0] * self.MAX_TOTAL_DRAFT_TOKENS
        # Context requests are not generation requests and must be left alone.
        assert ctx.num_draft_tokens == 0
        assert ctx.py_draft_tokens == []

    def test_one_model_mtp_preserves_zero_proposal_signal_for_rejection(self) -> None:
        gen = self._make_llm_request(0, LlmRequestState.GENERATION_IN_PROGRESS)
        ex = self._make_one_model_mtp_executor([gen], use_rejection_sampling=True)

        ex._prepare_and_schedule_batch()

        assert gen.num_draft_tokens == self.MAX_TOTAL_DRAFT_TOKENS
        assert gen.py_draft_tokens == [0] * self.MAX_TOTAL_DRAFT_TOKENS
        assert gen.py_needs_onehot_draft_probs

        batch = ScheduledRequests()
        batch.append_generation_request(gen)
        ex._handle_dynamic_draft_len(batch)

        assert ex.runtime_draft_len == self.MAX_TOTAL_DRAFT_TOKENS
        assert gen.py_needs_onehot_draft_probs
        assert gen.py_draft_tokens == [0] * self.MAX_TOTAL_DRAFT_TOKENS

    def test_one_model_mtp_preserves_sampler_draft_tokens(self) -> None:
        sampler_drafts = [7, 8]
        gen = self._make_llm_request(0, LlmRequestState.GENERATION_IN_PROGRESS)
        gen.py_draft_tokens = list(sampler_drafts)

        ex = self._make_one_model_mtp_executor([gen])
        ex._prepare_and_schedule_batch()

        assert gen.py_draft_tokens == sampler_drafts
        assert gen.num_draft_tokens == self.MAX_TOTAL_DRAFT_TOKENS


class TestAdpBalanceExcludesPadDummies:
    """The low-occupancy test must look at real decode work, not batch size.

    `_pad_attention_dp_dummy_request` gives an otherwise idle rank exactly one
    generation request so attention DP can make progress. Counting that dummy
    as decode work makes the rank look busy, which is precisely wrong for a
    check whose job is to notice idle ranks.
    """

    @staticmethod
    def _make_executor(per_rank, threshold):
        """per_rank: list of (num_ctx, num_gen, num_real) as allgathered."""
        executor = object.__new__(PyExecutor)
        executor.kv_connector_manager = None
        executor.dense_dwdp_manager = None
        executor.dist = Mock()
        executor.dist.tp_allgather_int64 = Mock(
            return_value=np.array([[ctx, gen, ctx + gen, real] for ctx, gen, real in per_rank])
        )
        executor.max_batch_size = 64
        executor.attention_dp_enable_balance = True
        executor.attention_dp_time_out_iters = 60
        executor.attention_dp_batching_wait_iters = 10
        executor.attention_dp_min_generation_requests = threshold
        executor.attention_dp_low_occupancy_timeout_iters = 0
        executor.adp_ctx_waiting_iters_count = 0
        executor.adp_ctx_batching_wait_iters_count = 0
        return executor

    @staticmethod
    def _make_generation_request(is_dummy):
        request = Mock()
        request.is_attention_dp_dummy = is_dummy
        return request

    @staticmethod
    def _make_context_request(num_tokens=4):
        request = Mock()
        request.get_tokens.return_value = [0] * num_tokens
        return request

    def test_padded_rank_counts_as_under_occupied(self):
        """A rank holding only a pad dummy has zero real decode work.

        Peer rank is padded: it reports one scheduled generation request and
        zero real ones. With a threshold of 1 the low-occupancy timeout of 0
        must be selected so the withheld context is released on this very
        iteration. Counting the dummy would leave the cross-rank minimum at 1,
        keep the 60-iteration timeout, and strand the context batch.
        """
        context_requests = [self._make_context_request()]
        # This rank has context and decode work; the peer is padded and has
        # no context request, so the batch is not aligned and the balancer
        # takes the timeout branch.
        executor = self._make_executor([(1, 4, 4), (0, 1, 0)], threshold=1)

        balanced = executor._balance_adp_requests(
            context_requests, [self._make_generation_request(False)]
        )

        assert balanced == context_requests
        assert executor.adp_ctx_waiting_iters_count == 0

    def test_busy_ranks_still_wait(self):
        """No rank is under-occupied, so the configured timeout still applies."""
        executor = self._make_executor([(1, 4, 4), (0, 4, 4)], threshold=1)

        balanced = executor._balance_adp_requests(
            [self._make_context_request()], [self._make_generation_request(False)]
        )

        assert balanced == []
        assert executor.adp_ctx_waiting_iters_count == 1

    def test_real_count_excludes_dummies(self):
        """The allgathered real count must not include the pad dummy."""
        executor = self._make_executor([(1, 2, 1)], threshold=0)

        executor._balance_adp_requests(
            [self._make_context_request()],
            [
                self._make_generation_request(True),
                self._make_generation_request(False),
            ],
        )

        gathered = executor.dist.tp_allgather_int64.call_args[0][0]
        assert gathered[1] == 2, "scheduled count keeps counting the dummy"
        assert gathered[3] == 1, "real count must exclude the dummy"


def _make_pp_relay_executor(*, pp_size: int, is_last_pp_rank: bool) -> PyExecutor:
    executor = make_partial_executor(
        max_beam_width=2,
        dist=Mock(
            spec=Distributed,
            pp_size=pp_size,
            tp_size=1,
            cp_size=1,
            is_last_pp_rank=is_last_pp_rank,
        ),
        model_engine=types.SimpleNamespace(attn_metadata=None, kv_cache_dtype_byte_size=2.0),
        capturable_guided_decoder=None,
        speculation_gate=None,
        enable_iter_perf_stats=False,
        enable_kv_cache_events=False,
        _disagg_coordinator=Mock(),
    )
    executor.dense_dwdp_manager = None
    for operation in (
        "_update_requests",
        "_handle_errors",
        "_handle_canceled_requests",
        "_handle_responses",
        "_enqueue_responses",
        "_commit_kv_cache_stats",
        "_flush_iter_stats_synced",
    ):
        setattr(executor, operation, Mock(return_value=[]))
    executor.num_micro_batches = pp_size
    executor.send_handles = [object() for _ in range(pp_size)]
    executor.wait_on_pp_send_handles = Mock()
    return executor


@pytest.mark.parametrize(("tp_size", "cp_size", "attention_dp"), [(2, 1, False), (1, 2, True)])
def test_pp_single_beam_relay_does_not_add_collectives(
    tp_size: int, cp_size: int, attention_dp: bool
) -> None:
    executor = _make_pp_relay_executor(pp_size=2, is_last_pp_rank=False)
    executor.max_beam_width = 1
    executor.enable_attention_dp = attention_dp
    executor.dist.tp_size = tp_size
    executor.dist.cp_size = cp_size
    executor.dist.tp_cp_allgather.return_value = [None, None]
    executor.dist.cp_allgather.return_value = [None, None]
    request = LlmRequest(
        request_id=7,
        input_tokens=[1, 2],
        max_new_tokens=4,
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    executor.active_requests = [request]
    scheduled = ScheduledRequests()
    scheduled.generation_requests = [request]
    sample_state = SampleState(requests=[request])

    executor._handle_executed_batch(
        BatchStatePP(scheduled_requests=scheduled, sample_state=sample_state)
    )

    executor._update_requests.assert_called_once_with(sample_state)
    executor._handle_errors.assert_not_called()
    executor.dist.tp_cp_allgather.assert_not_called()
    executor.dist.cp_allgather.assert_not_called()
    assert executor.active_requests == [request]


def test_sampler_error_reaches_each_pp_rank_without_partial_results():
    payload = None
    for rank in (2, 0, 1):
        executor = _make_pp_relay_executor(pp_size=3, is_last_pp_rank=rank == 2)
        executor.dist.is_second_last_pp_rank = rank == 1
        executor._beam_relay_stream = None
        executor.executed_batch_response_queue = Mock()
        executor.sampler = Mock()
        executor.sampler.prepare_pp_relay.side_effect = RuntimeError("relay probe")
        request = Mock()
        state = types.SimpleNamespace(requests=[request], host=object())
        batch = BatchStatePP(
            scheduled_requests=ScheduledRequests(), sample_state=state, microbatch_id=0
        )

        with (
            patch.object(executor.dist, "recv_object", return_value=payload),
            patch.object(executor.dist, "isend_object") as send,
        ):
            executor._ring_broadcast_sample_state(batch)

        assert batch.relay_error == (
            "Preparing the sample-state relay on the last pipeline rank failed: RuntimeError: relay probe"
        )
        executor.executed_batch_response_queue.put.assert_called_once_with(batch)
        request.py_result.get_diff.assert_not_called()
        request.py_result.apply_diff.assert_not_called()
        if rank != 1:
            payload = send.call_args.args[0]
            assert payload == (None, [], [], batch.relay_error)
        else:
            send.assert_not_called()


@pytest.mark.parametrize(
    ("failed_column", "attention_dp"),
    [(None, False), (0, False), (1, False), (1, True)],
)
def test_pp_relay_outcome_agrees_before_the_next_shared_schedule(
    failed_column: int | None, attention_dp: bool
) -> None:
    ranks = []
    batches = []
    payloads = [None, None]
    groups = [FakeDistGroup(world_size=2, tp_size=2) for _ in range(2)]
    for pp_rank in (1, 0):
        stage_ranks, stage_batches = [], []
        for column in range(2):
            executor = _make_pp_relay_executor(pp_size=2, is_last_pp_rank=pp_rank == 1)
            executor.enable_attention_dp = attention_dp
            executor.dist.tp_size = 2
            executor.dist.is_second_last_pp_rank = pp_rank == 0
            executor.dist.tp_cp_allgather.side_effect = groups[pp_rank].rank(column).tp_cp_allgather
            executor.dist.recv_object.return_value = payloads[column]
            executor._beam_relay_stream = None
            executor.executed_batch_response_queue = Mock()
            request = LlmRequest(
                request_id=7,
                input_tokens=[1, 2],
                max_new_tokens=4,
                sampling_config=SamplingConfig(2),
                is_streaming=False,
            )
            sibling = LlmRequest(
                request_id=8,
                input_tokens=[3],
                max_new_tokens=4,
                sampling_config=SamplingConfig(2),
                is_streaming=False,
            )
            executor.active_requests = [request, sibling]
            executor._handle_errors.side_effect = (
                lambda message, *, requests, owner=executor: owner.active_requests.remove(
                    requests[0]
                )
            )
            if pp_rank == 1 and column == failed_column:
                executor.sampler.prepare_pp_relay.side_effect = RuntimeError("relay probe")
            scheduled = ScheduledRequests()
            scheduled.generation_requests = [request]
            batch = BatchStatePP(
                scheduled_requests=scheduled,
                sample_state=SampleState(requests=[request]),
                microbatch_id=0,
            )
            executor._ring_broadcast_sample_state(batch)
            if pp_rank == 1:
                payloads[column] = executor.dist.isend_object.call_args.args[0]
            stage_ranks.append(executor)
            stage_batches.append(batch)
        ranks.insert(0, stage_ranks)
        batches.insert(0, stage_batches)

    for pp_rank, group in enumerate(groups):
        group.run(
            lambda column: ranks[pp_rank][column]._handle_executed_batch(batches[pp_rank][column])
        )
        for column, executor in enumerate(ranks[pp_rank]):
            failed = failed_column is not None and (not attention_dp or column == failed_column)
            expected_ids = [8] if failed else [7, 8]
            assert [request.request_id for request in executor.active_requests] == expected_ids
            assert executor._update_requests.call_count == (0 if failed else 1)
            assert executor._handle_errors.call_count == (1 if failed else 0)
            next_batch = ScheduledRequests()
            next_batch.generation_requests = executor.active_requests
            schedule = SerializableSchedulerOutput.from_scheduler_result(
                next_batch, [], len(expected_ids)
            )
            for peer in ranks[pp_rank] if not attention_dp else [executor]:
                restored, _, _ = schedule.to_scheduler_result(peer.active_requests)
                assert [
                    request.request_id for request in restored.generation_requests
                ] == expected_ids


@pytest.mark.parametrize("kv_manager_v2", [False, True])
def test_pp_relay_error_preserves_nonfinal_prefill_progress(kv_manager_v2: bool) -> None:
    executor = _make_pp_relay_executor(pp_size=2, is_last_pp_rank=False)
    executor._is_kv_manager_v2 = kv_manager_v2
    executor._update_v2_context_resources = Mock()
    executor._update_v2_generation_resources = Mock()
    prompt = LlmRequest(
        request_id=8,
        input_tokens=[1, 2, 3, 4, 5, 6],
        max_new_tokens=4,
        sampling_config=SamplingConfig(2),
        is_streaming=False,
    )
    prompt.context_current_position = 2
    prompt.context_chunk_size = 2
    decode = LlmRequest(
        request_id=7,
        input_tokens=[1],
        max_new_tokens=4,
        sampling_config=SamplingConfig(2),
        is_streaming=False,
    )
    decode.state = LlmRequestState.GENERATION_IN_PROGRESS
    executor.active_requests = [prompt, decode]
    executor._handle_errors.side_effect = (
        lambda message, *, requests: executor.active_requests.remove(requests[0])
    )
    scheduled = ScheduledRequests()
    scheduled.context_requests_chunking = [prompt]
    scheduled.generation_requests = [decode]
    executor._add_inflight_ids(scheduled)
    executed = BatchStatePP(
        scheduled_requests=scheduled,
        sample_state=SampleState(requests=[decode]),
        relay_error="sample-state relay failed",
    )

    executor._handle_executed_batch(executed)

    executor._handle_errors.assert_called_once_with("sample-state relay failed", requests=[decode])
    executor._update_requests.assert_not_called()
    assert executor.active_requests == [prompt]
    assert prompt.context_current_position == 2
    assert prompt.state == LlmRequestState.CONTEXT_INIT
    completed = executor.resource_manager.update_resources.call_args.args[0]
    assert completed.context_requests_chunking == [prompt]
    assert completed.context_requests_last_chunk == completed.generation_requests == []
    assert scheduled.generation_requests == [decode]
    assert not executor.inflight_req_ids
    if kv_manager_v2:
        executor._update_v2_context_resources.assert_called_once_with(completed)
        executor._update_v2_generation_resources.assert_called_once_with(completed)


def test_pp_promoted_context_waits_until_its_sample_state_is_applied() -> None:
    executor = _make_pp_relay_executor(pp_size=2, is_last_pp_rank=False)
    requests = [
        LlmRequest(
            request_id=request_id,
            input_tokens=[1, 2, 3, 4],
            max_new_tokens=4,
            sampling_config=SamplingConfig(2),
            is_streaming=False,
        )
        for request_id in (7, 8)
    ]
    promoted, chunking = requests
    for request in requests:
        request.context_chunk_size = 2
    executor.active_requests = requests
    scheduled = ScheduledRequests()
    scheduled.context_requests_chunking = requests.copy()
    executor._add_inflight_ids(scheduled)
    promoted.context_current_position = 2
    scheduled.reset_context_requests()
    executor._add_promoted_inflight_ids(scheduled)
    promoted.state = LlmRequestState.GENERATION_IN_PROGRESS
    scheduler = PyMicroBatchScheduler(max_batch_size=4, max_num_tokens=16)

    def assert_waiting() -> None:
        _, contexts, generation = scheduler.schedule(requests, executor.inflight_req_ids)
        assert contexts == [chunking]
        assert generation == []
        assert promoted.get_tokens(0) == [1, 2, 3, 4]

    assert_waiting()

    def apply_tokens(sample_state, resource_manager=None) -> None:
        assert_waiting()
        promoted.add_new_tokens([8, 9])

    executor._update_requests.side_effect = apply_tokens
    executor._handle_executed_batch(
        BatchStatePP(
            scheduled_requests=scheduled,
            sample_state=SampleState(requests=[promoted]),
        )
    )

    _, contexts, generation = scheduler.schedule(requests, executor.inflight_req_ids)
    assert contexts == [chunking]
    assert generation == [promoted]
    assert [promoted.get_tokens(beam)[-1] for beam in range(2)] == [8, 9]
    assert not executor.inflight_req_ids


@pytest.mark.parametrize("pp_size", [3, 4, 5])
def test_last_pp_rank_drains_only_the_relay_send_whose_recv_is_due(pp_size):
    """The first rank relays slot ``(m + 1 - pp_size) % n`` in iteration ``m``;
    the last rank must wait on exactly that slot before its forward. Waiting on
    the others blocks it on recvs the peer posts only after its next
    top-of-loop collectives, which need this rank (pp>=4 disagg deadlock)."""
    executor = _make_pp_relay_executor(pp_size=pp_size, is_last_pp_rank=True)

    for microbatch_id in range(pp_size):
        executor.wait_on_pp_send_handles.reset_mock()

        executor._drain_relay_sends_before_forward(microbatch_id)

        first_rank_relay_slot = (microbatch_id + 1 - pp_size) % pp_size
        executor.wait_on_pp_send_handles.assert_called_once_with(
            executor.send_handles, first_rank_relay_slot
        )


def test_non_last_pp_rank_drains_every_relay_send():
    executor = _make_pp_relay_executor(pp_size=4, is_last_pp_rank=False)

    executor._drain_relay_sends_before_forward(2)

    waited = sorted(call.args[1] for call in executor.wait_on_pp_send_handles.call_args_list)
    assert waited == [0, 1, 2, 3]


@pytest.mark.parametrize("loop", ["overlap", "pp"])
def test_v2_generation_update_runs_before_cancel_and_responses(loop):
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor.dense_dwdp_manager = None
    batch = ScheduledRequests()
    batch.added_inflight_req_ids = [7]
    metadata = object()
    executor._is_kv_manager_v2 = True
    executor.model_engine = types.SimpleNamespace(
        attn_metadata=metadata, kv_cache_dtype_byte_size=2.0
    )
    executor.kv_cache_manager = Mock()
    executor.resource_manager = Mock()
    executor.enable_kv_cache_events = False
    executor.enable_iter_perf_stats = False
    executor.capturable_guided_decoder = None
    events = []
    executor._handle_canceled_requests = Mock(side_effect=lambda: events.append("cancel"))
    executor.kv_cache_manager.update_resources.side_effect = lambda *args: events.append(
        "target_update"
    )
    executor._handle_responses = Mock(side_effect=lambda **kwargs: events.append("responses"))
    executor.resource_manager.update_resources.side_effect = lambda *args, **kwargs: events.append(
        "other_updates"
    )

    if loop == "overlap":
        executor.previous_batch = BatchState(
            scheduled_requests=batch, sample_state=SampleState(requests=[])
        )
        executor.enable_early_first_token_response = False
        executor._merge_pending_transfer_responses = Mock()
        executor._process_previous_batch()
    else:
        executor._update_requests = Mock()
        executor.speculation_gate = None
        executor.enable_attention_dp = False
        executor.dist = Mock(tp_size=1, cp_size=1)
        executor._update_v2_context_resources = Mock()
        executor.kv_cache_transceiver = None
        executor._flush_pending_transfer_responses = Mock()
        executor._merge_pending_transfer_responses = Mock()
        executor._disagg_coordinator = Mock()
        executor._remove_inflight_ids = Mock()
        executor._commit_kv_cache_stats = Mock()
        executor._flush_iter_stats_synced = Mock()
        executor._disagg_pp_termination_handler = None
        executor._handle_executed_batch(
            verify_instance(
                types.SimpleNamespace(
                    scheduled_requests=batch,
                    sample_state=SampleState(requests=[]),
                    iter_start_time=0,
                    iter_stats=None,
                    iter_id=None,
                    scheduled_batch_stats=None,
                    gpu_forward_start_event=None,
                    gpu_forward_end_event=None,
                    gpu_forward_events_from_perf_pool=False,
                    guided_batch_id=None,
                    guided_failures=None,
                    multistep_prefix=(),
                    microbatch_id=-1,
                    relay_error=None,
                    disk_poison_error=None,
                    disk_poison_settled=False,
                    guided_decoder_failures=[],
                ),
                "tensorrt_llm._torch.pyexecutor.py_executor:BatchStatePP",
                members_only=True,
            )
        )
        # Only the handled microbatch's survivors may retire.
        executor._handle_responses.assert_called_once_with(handled_inflight_ids=[7])

    assert events == ["target_update", "cancel", "responses", "other_updates"]
    executor.kv_cache_manager.update_resources.assert_called_once_with(batch, metadata, 2.0)
    executor.resource_manager.update_resources.assert_called_once_with(
        batch, metadata, 2.0, skip_kv_cache_manager=True
    )


def test_pp_guided_failure_is_relayed_and_failed_when_its_microbatch_is_handled():
    """Only the last PP rank finds guided decoding failures; the others fail them from the relay.

    A failed request sends no KV, and its error precedes the batch's KV send and response flush.
    """
    request, sibling = (
        types.SimpleNamespace(py_request_id=i, py_result=MagicMock()) for i in (7, 8)
    )
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [request, sibling]
    executed = BatchStatePP(
        scheduled_requests=batch,
        sample_state=types.SimpleNamespace(requests=[request, sibling], host=None),
        microbatch_id=0,
    )
    executor = MagicMock(
        enable_iter_perf_stats=False,
        enable_attention_dp=False,
        _disagg_pp_termination_handler=None,
    )
    executor.dist = MagicMock(
        tp_size=1,
        cp_size=1,
        is_last_pp_rank=False,
        is_second_last_pp_rank=False,
    )
    executor.dist.recv_object.return_value = ("host", [None, None], [(7, "bad grammar")], None)
    executor.send_handles = [None]
    executor._handle_guided_decoder_errors = types.MethodType(
        PyExecutor._handle_guided_decoder_errors, executor
    )

    PyExecutor._ring_broadcast_sample_state(executor, executed)
    PyExecutor._handle_executed_batch(executor, executed)

    # A middle rank relays them on to the next one.
    assert executor.dist.isend_object.call_args.args[0][2] == [(7, "bad grammar")]
    executor._handle_errors.assert_called_once_with(
        "bad grammar", requests=[request], charge_budget=False
    )
    executor._send_kv_async.assert_called_once_with([sibling])
    calls = [name for name, *_ in executor.method_calls]
    assert calls.index("_handle_errors") < calls.index("_send_kv_async")
    assert calls.index("_send_kv_async") < calls.index("_flush_pending_transfer_responses")
    assert calls.index("_flush_pending_transfer_responses") < calls.index("_handle_responses")


# -- first-token logprobs and logits transferred from prefill -----------------


def _prepared_gen_request(rid: int, py_result: PyResult, **disagg_params) -> types.SimpleNamespace:
    """Generation request at its first decoding step, carrying what the
    context side transferred for the first token."""
    transferred = {
        "first_gen_log_probs": None,
        "first_gen_logits": None,
        "ctx_usage": None,
        **disagg_params,
    }
    request = make_llm_request_stub(
        py_request_id=rid,
        py_decoding_iter=1,
        py_batch_idx=None,
        py_result=py_result,
        cached_tokens=0,
        py_draft_tokens=[],
        py_per_pos_drafted=[],
        py_per_pos_accepted=[],
        py_total_draft_tokens=0,
        py_total_accepted_draft_tokens=0,
        py_disaggregated_params=types.SimpleNamespace(**transferred),
    )
    request.create_response = lambda: LlmResponse(request_id=rid, result=LlmResult(b"", py_result))
    return request


def _first_token_executor(*, overlap: bool) -> PyExecutor:
    """Bare single-rank executor whose first-token response path runs for real."""
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor.dense_dwdp_manager = None
    executor.should_exclude_last_generation_logits = overlap
    executor.dist = types.SimpleNamespace(
        rank=0, world_size=1, mapping=types.SimpleNamespace(tp_group=[0])
    )
    executor.enable_attention_dp = False
    executor.gather_all_responses = False
    executor._response_channel = ResponseChannel()
    return executor


class _CpuPlacedTorch:
    """``torch`` as py_executor sees it, with device placement pinned to the CPU."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def device(*_args, **_kwargs):
        return torch.device("cpu")


def test_prefill_logprobs_lead_the_generation_logprobs_one_entry_per_token():
    """The first token was sampled on the context side; its logprob arrives in
    the disaggregated params and is prepended before any decode step, so the
    generation side reports exactly one entry per generated token. Beam search
    does not carry per-beam first-token logprobs and prepends nothing."""
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor.dense_dwdp_manager = None
    py_result = PyResult(prompt_len=4, max_new_tokens=4, return_log_probs=True)
    first_token = {7: types.SimpleNamespace(logprob=-0.5, rank=None)}
    request = _prepared_gen_request(1, py_result, first_gen_log_probs=[first_token])

    executor._maybe_prepend_logprobs_and_logits(request, beam_width=1)
    second_token = {9: types.SimpleNamespace(logprob=-1.0, rank=None)}
    py_result.append_log_probs([[second_token]])  # the first decode step

    assert py_result.log_probs == [[first_token, second_token]]
    assert py_result.cum_log_probs == [-1.5]

    beam_result = PyResult(prompt_len=4, max_new_tokens=4, return_log_probs=True)
    beam_request = _prepared_gen_request(2, beam_result, first_gen_log_probs=[first_token])
    executor._maybe_prepend_logprobs_and_logits(beam_request, beam_width=2)
    assert beam_result.log_probs is None


@pytest.mark.parametrize("overlap", [False, True], ids=["overlap_off", "overlap_on"])
def test_first_token_response_carries_the_prefill_logits(monkeypatch, overlap):
    """The logits prefill produced for the first token arrive in the
    disaggregated params, are prepended by the executor, and the first
    streaming response must report them. Under the overlap scheduler the
    latest chunk is normally excluded and it is the only chunk at this point,
    so the executor snapshots it onto the response; that snapshot must survive
    the next decode step appending its own logits."""
    executor = _first_token_executor(overlap=overlap)
    executor.device_id = 0
    # The prepend moves each transferred tensor onto the executor's CUDA
    # device; on this CPU-only test that placement resolves to the CPU.
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.py_executor.torch", _CpuPlacedTorch())
    py_result = PyResult(
        prompt_len=4,
        max_new_tokens=4,
        use_device_memory=False,
        streaming=True,
        return_generation_logits=True,
        exclude_last_generation_logits=overlap,
        use_chunked_generation_logits=False,
    )
    first_logits = torch.arange(6, dtype=torch.float32).reshape(1, 1, 6)
    request = _prepared_gen_request(1, py_result, first_gen_logits=[first_logits])

    executor._maybe_prepend_logprobs_and_logits(request, beam_width=1)
    executor._handle_first_token_response(types.SimpleNamespace(generation_requests=[request]))

    (response,) = executor._response_channel.responses[1]
    assert torch.equal(response.result.generation_logits, first_logits.transpose(0, 1))
    if overlap:
        # Read through the shared result the excluded latest chunk is invisible;
        # only the snapshot on the response carries it.
        assert py_result.generation_logits is None
        py_result.append_generation_logits(first_logits + 10)  # the next decode step lands
        assert torch.equal(response.result.generation_logits, first_logits.transpose(0, 1))


def _make_gen_only_stream_request(request_id, decoding_iter):
    request = MagicMock()
    request.py_request_id = request_id
    request.is_attention_dp_dummy = False
    request.py_kv_transfer_timed_out = False
    request.is_generation_only_request = True
    request.is_disagg_generation_transmission_in_progress = False
    request.py_csa2_remote_tail_mode = None
    request.py_draft_tokens = []
    request.py_decoding_iter = decoding_iter
    request.return_perf_metrics = False
    request.is_finished = False
    request.py_gen_first_emitted = False
    request.py_total_draft_tokens = 0
    return request


def _make_stream_executor(requests):
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor.dense_dwdp_manager = None
    executor.active_requests = list(requests)
    executor.perf_manager = MagicMock()
    executor.iter_counter = 1
    executor.stream_interval = 20
    executor.first_content_emit_iters = 1
    executor.disable_overlap_scheduler = False
    executor.dist = types.SimpleNamespace(rank=0, world_size=1)
    executor.kv_cache_transceiver = None
    executor.enable_attention_dp = False
    executor._enqueue_responses = MagicMock()
    return executor


def test_disagg_gen_first_step_is_streamed_once():
    # Under the overlap scheduler a generation-only request skips iteration 1
    # (the CTX returned the first token); its first GEN step is iteration 2.
    request = _make_gen_only_stream_request(1, decoding_iter=2)
    executor = _make_stream_executor([request])

    PyExecutor._handle_responses(executor)
    assert request.create_response.call_count == 1
    assert request.py_gen_first_emitted is True

    # Later steps follow stream_interval again.
    request.py_decoding_iter = 3
    executor.active_requests = [request]
    PyExecutor._handle_responses(executor)
    assert request.create_response.call_count == 1


def test_dynamo_recompile_limit_is_reapplied_on_the_worker_thread():
    """torch keeps each Dynamo config value per thread: the limit the engine sets while it is built does
    not reach PyExecutor's worker thread, which applies it again."""
    from tensorrt_llm._torch.pyexecutor.engine.model_setup import DYNAMO_RECOMPILE_LIMIT

    config = torch._dynamo.config
    original = config.cache_size_limit
    seen = {}
    executor = object.__new__(PyExecutor)
    executor._uses_torch_compile = True

    def worker():
        seen["inherited"] = config.cache_size_limit
        PyExecutor._apply_dynamo_recompile_limit(executor)
        seen["applied"] = config.cache_size_limit

    config.cache_size_limit = DYNAMO_RECOMPILE_LIMIT
    try:
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
    finally:
        config.cache_size_limit = original
    assert seen["inherited"] != DYNAMO_RECOMPILE_LIMIT, (
        "Dynamo config is process-wide; drop the hook"
    )
    assert seen["applied"] == DYNAMO_RECOMPILE_LIMIT


def _streaming_response_executor() -> PyExecutor:
    executor = _first_token_executor(overlap=True)
    executor.perf_manager = Mock()
    executor.iter_counter = 1
    executor.stream_interval = 1
    executor.kv_cache_transceiver = None
    executor.force_terminate_ctx_for_partial_reuse = False
    executor._terminate_request = Mock()
    return executor


@pytest.mark.parametrize("stage", [False, True])
def test_early_response_suppresses_repeat_and_leaves_terminal_for_normal_pass(stage: bool) -> None:
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import executor as native

    executor = _streaming_response_executor()
    request = LlmRequest(
        request_id=42,
        input_tokens=[1, 2, 3],
        max_new_tokens=2,
        sampling_config=native.SamplingConfig(),
        is_streaming=True,
    )
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    request.add_new_tokens([4])
    request.py_decoding_iter = 1
    executor.active_requests = [request]
    executor._stage_responses_enabled = stage
    executor._start_response_staging_iteration()
    batch = types.SimpleNamespace(all_requests=lambda: [request])

    executor._emit_first_token_responses(batch)
    assert len(executor._response_channel.responses[42]) == 1
    assert not executor._response_channel.responses[42][0].result.is_final
    executor._handle_responses(emit_first_iter=False)
    assert len(executor._response_channel.responses[42]) == 1
    executor._terminate_request.assert_not_called()

    request.finish_by_reason(native.FinishReason.CANCELLED)
    executor._emit_first_token_responses(batch)
    assert len(executor._response_channel.responses[42]) == 1
    executor._handle_responses(emit_first_iter=False)
    if stage:
        assert len(executor._response_channel.responses[42]) == 1
        executor._flush_staged_responses()
    assert len(executor._response_channel.responses[42]) == 2
    assert executor._response_channel.responses[42][-1].result.is_final
    executor._terminate_request.assert_called_once_with(request)
    executor._handle_responses(emit_first_iter=False)
    assert len(executor._response_channel.responses[42]) == 2
    assert executor._terminate_request.call_count == 1


@pytest.mark.parametrize("gen_only", [False, True], ids=["aggregated-overlap", "gen-only"])
def test_early_and_final_tokens_stay_in_order_across_return_sequences(gen_only: bool) -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import _import_first_gen_tokens
    from tensorrt_llm.bindings import executor as native

    executor = _streaming_response_executor()
    executor.disable_overlap_scheduler = False
    executor._can_release_request = Mock(return_value=True)
    executor._free_request_resources = Mock()
    executor._release_multimodal_resources = Mock()
    executor._terminate_request.side_effect = executor._do_terminate_request
    channel = executor._response_channel
    result_queue = Mock()
    channel.register([42], result_queue)
    parent = LlmRequest(
        request_id=42,
        client_id=7,
        llm_request_type=(
            LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
            if gen_only
            else LlmRequestType.LLMREQUEST_TYPE_CONTEXT_AND_GENERATION
        ),
        input_tokens=[1, 2, 3],
        max_new_tokens=2,
        sampling_config=native.SamplingConfig(beam_width=1, num_return_sequences=2),
        is_streaming=True,
        exclude_input_from_output=True,
    )
    parent.create_child_request(43)
    (child,) = parent.child_requests
    executor.active_requests = [parent, child]
    for request, token in ((parent, 10), (child, 20)):
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
        if gen_only:
            request.context_phase_params = native.ContextPhaseParams(
                [token], request.py_request_id, None, None, None, None
            )
            _import_first_gen_tokens(request, beam_width=1)
        else:
            request.add_new_tokens([token])
        request.py_decoding_iter = 1
    batch = ScheduledRequests()
    batch.generation_requests = [parent, child]
    if gen_only:
        executor._handle_first_token_response(batch)
    else:
        executor._emit_first_token_responses(batch)

    # Finish the parent one step earlier. The child still needs the parent's queue.
    for request, token in ((parent, 11), (child, 21)):
        request.add_new_tokens([token])
        request.py_decoding_iter = 2
        request.finish_by_reason(native.FinishReason.LENGTH)
        executor._handle_responses(emit_first_iter=False)

    responses = channel.await_single(42, 0, **_NO_EXECUTOR_ERROR)
    assert len(responses) == 4
    assert channel.await_single(43, 0, **_NO_EXECUTOR_ERROR) == []
    assert [call.args for call in result_queue.put_response.remote.call_args_list] == [
        (7, response) for response in responses
    ]
    assert 42 not in channel.result_wait_queues
    results = [response.result.get_result() for response in responses]
    assert [result.is_final for result in results] == [False, False, False, True]
    for index, tokens in enumerate(([10, 11], [20, 21])):
        assert [r.output_token_ids for r in results if r.sequence_index == index] == [
            [[token]] for token in tokens
        ]
    assert [args[0] for args, _ in executor._terminate_request.call_args_list] == [parent, child]


@pytest.mark.parametrize(
    ("kv_is_v2", "draft_kind", "cross_kind", "transceiver_reads", "expected"),
    [
        (True, None, None, None, False),
        (True, "v2", "v2", False, False),
        (False, None, None, None, True),
        (True, "v1", None, False, True),
        (True, None, "v1", False, True),
        (True, None, None, True, True),
    ],
)
def test_track_unique_tokens_contract(
    kv_is_v2: bool,
    draft_kind: str | None,
    cross_kind: str | None,
    transceiver_reads: bool | None,
    expected: bool,
) -> None:
    """Pure V2 KV managers (even with block reuse) skip C++ UniqueToken tracking,
    while V1 managers and unique-token-reading transceivers keep it enabled."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    def _make_v2():
        mgr = object.__new__(KVCacheManagerV2)
        mgr.enable_block_reuse = True
        return mgr

    def _make_optional(kind: str | None):
        if kind == "v2":
            return _make_v2()
        if kind == "v1":
            return types.SimpleNamespace(enable_block_reuse=False)
        return None

    kv_mgr = _make_v2() if kv_is_v2 else types.SimpleNamespace(enable_block_reuse=False)
    draft_mgr = _make_optional(draft_kind)
    cross_mgr = _make_optional(cross_kind)
    transceiver = (
        None
        if transceiver_reads is None
        else types.SimpleNamespace(reads_unique_tokens=transceiver_reads)
    )
    assert (
        PyExecutor._should_track_unique_tokens(kv_mgr, draft_mgr, cross_mgr, transceiver)
        is expected
    )


@pytest.mark.parametrize("route", [None, "transceiver", "connector"])
def test_kv_transfer_routes_cannot_rebalance_pools(route: str | None) -> None:
    """A KV transceiver or connector, the routes completion reservation runs on, blocks rebalance."""
    executor = object.__new__(PyExecutor)
    executor.enable_kv_pool_rebalance = True
    executor._sleeping_memory_tags = set()
    executor.is_warmup = False
    executor.is_shutdown = False
    executor.drafter = None
    executor.iter_counter = 0
    executor._rebalance_check_interval = 1
    executor.kv_cache_transceiver = Mock() if route == "transceiver" else None
    executor.kv_connector_manager = Mock() if route == "connector" else None
    assert executor._can_pause_for_rebalance() is (route is None)


def test_gpu_mem_usage_sampler_throttles_within_interval_and_refreshes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First query reads mem_get_info; calls inside the interval reuse cache; expiry refreshes."""
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod

    now = [100.0]
    samples = iter([(300, 1000), (200, 1000), (100, 1000)])
    calls = 0

    def fake_mem_get_info() -> tuple[int, int]:
        nonlocal calls
        calls += 1
        return next(samples)

    monkeypatch.setattr(py_executor_mod.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(py_executor_mod.torch.cuda, "mem_get_info", fake_mem_get_info)

    sampler = _GpuMemUsageSampler()
    interval = _GPU_MEM_USAGE_REFRESH_INTERVAL_S

    assert sampler.get() == 700
    assert calls == 1

    # Still within the refresh interval: returns cached value without querying CUDA.
    now[0] = 100.0 + interval - 1e-3
    assert sampler.get() == 700
    assert calls == 1

    # Exact expiry triggers a fresh query and advances the next refresh deadline.
    now[0] = 100.0 + interval
    assert sampler.get() == 800
    assert calls == 2

    now[0] = 100.0 + 2.0 * interval - 0.5
    assert sampler.get() == 800
    assert calls == 2

    # Past the refreshed interval triggers another update.
    now[0] = 100.0 + 3.0 * interval
    assert sampler.get() == 900
    assert calls == 3
