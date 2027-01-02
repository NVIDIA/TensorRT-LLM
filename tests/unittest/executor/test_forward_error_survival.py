# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Forward-failure survival and multimodal admission validation.

- The executor loops handle a None forward result: the overlap and
  non-overlap loops skip the iteration's sampling and bookkeeping and keep
  running, while the PP loop raises an explicit fatal on the last PP rank
  (inter-PP peers cannot skip a microbatch in lockstep).
- `PyExecutor._validate_request` calls the model-provided
  `validate_multimodal_request_data` hook so a model can reject a bad
  multimodal payload at admission, failing only that request.
- Error cleanup does not race in-flight device work: `_handle_errors`
  waits for the model engine's async input copy before freeing, parks
  failures whose KV blocks an unpinned transfer still touches until the
  transfer completes, and `_terminate_request` defers the free while the
  async transfer manager holds a claim.

All CUDA/MPI machinery is bypassed via object.__new__ + attribute
injection; the loop bodies and the `_validate_request` call site are
real code.
"""

import queue
import threading
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from tensorrt_llm._torch.models.modeling_multimodal_mixin import EncoderGroup, MultimodalModelMixin
from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
    REQUEST_ID_RETIREMENT_VOTE_REQUEST_ID,
    ExecutorRequestQueue,
    RequestQueueItem,
)
from tensorrt_llm._torch.pyexecutor.llm_request import (
    LlmRequestState,
    LlmResponse,
    executor_request_to_llm_request,
)
from tensorrt_llm._torch.pyexecutor.py_executor import BatchState, PyExecutor
from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm._torch.pyexecutor.scheduler import FCFSWaitingQueue
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import ScheduledRequests
from tensorrt_llm._torch.route_capture import RouteCapture
from tensorrt_llm.bindings.executor import Request, SamplingConfig
from tensorrt_llm.bindings.internal.batch_manager import ReqIdsSet
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalItemMetadata,
)

pytestmark = pytest.mark.cpu_only


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class _AcceptingModel(MultimodalModelMixin):
    """Model that relies on the mixin's default admission hook."""


class _RejectingModel(MultimodalModelMixin):
    def validate_multimodal_request_data(self, mm_data: dict) -> None:
        raise ValueError("multimodal payload exceeds the encoder budget")


def _request(mm_data=None):
    return SimpleNamespace(
        kv_cache_retention_config=None,
        py_disaggregated_params=None,
        sampling_config=None,
        py_multimodal_data=mm_data,
        raise_if_validation_failed=Mock(),
        child_requests=[],
    )


def _request_with_id(request_id: int, input_len: int = 3) -> Request:
    return Request(
        input_token_ids=list(range(1, input_len + 1)),
        max_tokens=4,
        sampling_config=SamplingConfig(),
        disagg_request_id=request_id,
    )


def _validating_executor(model):
    """Executor shell exposing only what _validate_request touches."""
    executor = object.__new__(PyExecutor)
    executor.kv_cache_transceiver = None
    executor.kv_cache_manager = None
    executor._is_kv_manager_v2 = False
    executor.model_engine = SimpleNamespace(model=model)
    executor.sampler = Mock()
    executor._validate_token_id_range = Mock()
    executor._validate_request_budget = Mock()
    executor._validate_embedding_bias = Mock()
    executor._num_embeddings = 1234
    return executor


def _scheduled_batch():
    batch = ScheduledRequests()
    batch.generation_requests = [SimpleNamespace(py_batch_idx=0, is_attention_dp_dummy=False)]
    return batch


def _loop_executor(monkeypatch: pytest.MonkeyPatch) -> PyExecutor:
    """Executor shell whose one scheduled batch fails its forward.

    The first iteration schedules a batch whose forward returns None; the
    second observes shutdown. Executor-owned helpers are stubbed; the loop
    body under test is real.
    """
    for target in ("torch.cuda.set_device", "cudart.cudaSetDevice", "CUASSERT"):
        monkeypatch.setattr(f"tensorrt_llm._torch.pyexecutor.py_executor.{target}", Mock())

    executor = object.__new__(PyExecutor)
    executor.device_id = 0
    profiler = MagicMock()
    profiler.__enter__.return_value = Mock()
    executor._profiler = Mock(return_value=profiler)
    executor.hang_detector = MagicMock()
    executor._step_scope = MagicMock()
    executor.perf_manager = MagicMock()
    executor.perf_manager.enabled = False
    executor.perf_manager.create_timing_events.return_value = (None, None, None)

    executor.enable_iter_perf_stats = False
    executor.enable_attention_dp = False
    executor.is_benchmark_disagg = False
    executor.iter_counter = 0
    executor._resource_governor_enabled = False
    executor._is_kv_manager_v2 = False
    executor._mm_encoder_item_scheduling_enabled = False
    executor.enable_early_first_token_response = False
    executor.kv_cache_transceiver = None
    executor.kv_connector_manager = None
    executor.guided_decoder = None
    executor.capturable_guided_decoder = None
    executor.drafter = None
    executor.dwdp_manager = None
    executor.dense_dwdp_manager = None
    executor.speculation_gate = None
    executor.model_engine = SimpleNamespace(
        attn_metadata=None, kv_cache_dtype_byte_size=None, spec_metadata=None
    )
    executor.previous_batch = None
    executor.has_previous_draft_tokens = False
    executor.enable_kv_cache_events = False
    executor.active_requests = []
    executor.waiting_queue = []
    executor.control_requests = []
    executor.inflight_req_ids = set()
    executor._transfer_held_failures = {}
    executor._pending_transfer_responses = []
    executor._overlap_request_id_holds = {}
    executor._overlap_deferred_request_id_releases = {}
    executor.is_shutdown = False
    executor.dist = Mock(tp_size=1, world_size=1)

    executor._disagg_coordinator = MagicMock()
    executor._disagg_coordinator.handle_errors_synced.return_value = False
    executor.resource_manager = MagicMock()

    batches = iter([(_scheduled_batch(), None), (None, None)])
    executor._prepare_and_schedule_batch = lambda defer_gen_receives=False: next(batches)
    executor._can_queue = Mock(return_value=(True, True))
    executor._kv_connector_start_batch = Mock(return_value=(True, True))
    executor._check_benchmark_disagg_gate = Mock(return_value=(True, False))
    executor._forward_step = Mock(return_value=None)
    for name in (
        "_prepare_disagg_gen_transmission_complete",
        "_handle_dynamic_draft_len",
        "_kv_connector_terminate_requests",
        "_finalize_adp_dummy_allocation",
        "_commit_kv_cache_stats",
        "_flush_pending_transfer_responses",
        "_flush_iter_stats_synced",
        "_wait_for_model_engine_input_copy",
        "_enqueue_responses",
        "_update_generation_requests_that_will_complete_next_iteration",
        "_sample_async",
        "_update_request_states",
        "_update_requests",
        "_send_kv_async",
        "_handle_canceled_requests",
        "_handle_responses",
        "_handle_guided_decoder_errors",
        "_handle_nonfinite_logits",
        "_merge_pending_transfer_responses",
        "_maybe_prefetch_next_iter_mm_encoders",
        "_submit_encoder_step",
        "_run_encoder_step",
        "_revert_unexecuted_alloc",
    ):
        setattr(executor, name, Mock())
    return executor


# ---------------------------------------------------------------------------
# The mixin hook contract
# ---------------------------------------------------------------------------


def test_mixin_hook_accepts_full_request_encoders():
    assert _AcceptingModel().validate_multimodal_request_data({"image": object()}) is None


def test_mixin_hook_override_can_reject():
    with pytest.raises(ValueError, match="encoder budget"):
        _RejectingModel().validate_multimodal_request_data({"image": object()})


# ---------------------------------------------------------------------------
# The _validate_request call site
# ---------------------------------------------------------------------------


def test_validate_request_rejects_via_model_hook():
    executor = _validating_executor(_RejectingModel())
    with pytest.raises(ValueError, match="encoder budget"):
        PyExecutor._validate_request(executor, _request(mm_data={"image": object()}))


def test_validate_request_accepts_when_model_hook_accepts():
    executor = _validating_executor(_AcceptingModel())
    PyExecutor._validate_request(executor, _request(mm_data={"image": object()}))


def test_validate_request_skips_hook_for_text_only_requests():
    model = Mock(spec=["validate_multimodal_request_data"])
    executor = _validating_executor(model)
    PyExecutor._validate_request(executor, _request(mm_data=None))
    model.validate_multimodal_request_data.assert_not_called()


def test_validate_request_accepts_models_without_the_hook():
    executor = _validating_executor(object())
    PyExecutor._validate_request(executor, _request(mm_data={"image": object()}))


@pytest.mark.parametrize("groups", ["declared", "gemma4-unified"])
def test_grouped_admission_rejects_only_the_request_missing_lengths(groups):
    payload = {"audio": {"audio_features": torch.ones(1, 1, 2)}}
    refs = [("audio", 0)]
    if groups == "declared":
        model = _AcceptingModel()
        model.mm_encoder_groups = (EncoderGroup(("audio",), Mock()),)
        bad = _request(payload)
    else:
        pytest.importorskip("transformers", minversion="5.5.0")
        from tensorrt_llm._torch.models.modeling_gemma4_unified import (
            Gemma4UnifiedForConditionalGeneration,
        )

        model = Gemma4UnifiedForConditionalGeneration.__new__(Gemma4UnifiedForConditionalGeneration)
        bad = _request(
            {**payload, MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(refs)}
        )
    valid = _request(
        {
            **payload,
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                refs, output_embedding_lengths=[1]
            ),
        }
    )
    executor = _validating_executor(model)
    executor._mm_encoder_item_scheduling_enabled = False
    executor.waiting_queue = []
    executor.active_requests = []
    executor._fetch_new_requests = Mock(return_value=[bad, valid])
    executor._handle_errors = Mock()

    assert executor._fetch_and_activate_new_requests() == [valid]
    assert executor.active_requests == [valid]
    executor._handle_errors.assert_called_once_with(
        "The input processor did not return an item record with per-item output lengths",
        requests=[bad],
        charge_budget=False,
    )


# ---------------------------------------------------------------------------
# Loop-level None handling
# ---------------------------------------------------------------------------


def test_executor_loop_survives_a_failed_forward(monkeypatch):
    executor = _loop_executor(monkeypatch)

    PyExecutor._executor_loop(executor)

    executor._forward_step.assert_called_once()
    executor._sample_async.assert_not_called()
    executor._update_request_states.assert_not_called()
    # The loop reached the scheduling-observed shutdown, i.e. it survived the
    # failed-forward iteration instead of crashing on batch_outputs['logits'].
    assert executor._event_loop_completed


def test_executor_loop_overlap_survives_a_failed_forward(monkeypatch):
    executor = _loop_executor(monkeypatch)
    # A previous batch holding timing events borrowed from the perf pool.
    # Dropping it on the failed iteration skips _process_iter_stats, which
    # normally returns them, so the loop must release them itself.
    prev_start, prev_end = object(), object()
    executor.previous_batch = BatchState(
        scheduled_requests=_scheduled_batch(),
        sample_state=None,
        gpu_forward_start_event=prev_start,
        gpu_forward_end_event=prev_end,
        gpu_forward_events_from_perf_pool=True,
    )
    executor._hold_overlap_request_ids(executor.previous_batch.scheduled_requests)

    PyExecutor._executor_loop_overlap(executor)

    executor._forward_step.assert_called_once()
    executor._sample_async.assert_not_called()
    # The failed iteration must not become a previous batch for the next
    # iteration's bookkeeping.
    assert executor.previous_batch is None
    assert executor._overlap_request_id_holds == {}
    # The dropped previous batch's borrowed events went back to the pool
    # (exactly once: the failed iteration itself borrowed none).
    executor.perf_manager.release_forward_timing_events.assert_called_once_with(
        prev_start, prev_end
    )
    assert executor._event_loop_completed


def test_overlap_retains_request_id_until_last_batch_is_processed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = _loop_executor(monkeypatch)
    executor.dist.rank = 0
    executor.dist.cp_size = 1
    executor.dist.has_pp = False
    executor._is_kv_manager_v2 = True
    executor._can_pause_for_rebalance = Mock(return_value=False)
    executor._intake_window = threading.Event()
    executor._response_channel = ResponseChannel()
    executor._prefetched_request_ids = set()
    executor._disagg_pp_termination_handler = None
    executor.gather_all_responses = False
    executor.sampler = Mock()
    executor.draft_model_engine = None
    executor.executor_request_queue = ExecutorRequestQueue(
        dist=executor.dist,
        max_batch_size=4,
        enable_iter_perf_stats=False,
        batch_wait_timeout_ms=0,
    )
    request_id = 1 << 40

    new_request = partial(_request_with_id, request_id)

    executor.executor_request_queue.enqueue_request(new_request())
    item = executor.executor_request_queue.request_queue.get_nowait()
    request = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    executor.active_requests = [request]
    executor._response_channel.register([request_id], Mock())

    cache = object()
    replacement_cache = object()
    caches = {request_id: cache}
    cache_reads = []
    executor.resource_manager.free_resources.side_effect = lambda finished: caches.pop(
        finished.py_request_id, None
    )

    def update_resources(scheduled_requests, *_: object) -> None:
        cache_reads.extend(
            caches.get(active.py_request_id) for active in scheduled_requests.all_requests()
        )

    executor.kv_cache_manager = Mock(update_resources=update_resources)
    executor.kv_cache_manager.is_preemption_pending.return_value = False
    scheduled_batch = ScheduledRequests()
    scheduled_batch.generation_requests = [request]
    empty_batch = ScheduledRequests()
    iterations = 0

    def next_batch(defer_gen_receives: bool = False):
        nonlocal iterations
        iterations += 1
        if iterations <= 2:
            return scheduled_batch, None
        if iterations == 3:
            with pytest.raises(ValueError, match="already in use"):
                executor.executor_request_queue.enqueue_request(new_request())
            return empty_batch, None
        assert executor.executor_request_queue.enqueue_request(new_request()) == request_id
        caches[request_id] = replacement_cache
        return None, None

    executor._prepare_and_schedule_batch = next_batch
    executor._can_queue = Mock(side_effect=[(True, True), (True, True), (False, False)])
    executor._forward_step = Mock(return_value={"logits": object()})
    executor._sample_async = Mock(return_value=SimpleNamespace(sampler_event=Mock(), device=None))
    completed = False

    def handle_responses(emit_first_iter: bool = True, *, include_latest_logits: bool = False):
        nonlocal completed
        if completed:
            return []
        completed = True
        request.state = LlmRequestState.GENERATION_TO_COMPLETE
        executor.active_requests.remove(request)
        executor._terminate_request(request)
        return [request]

    executor._handle_responses = handle_responses
    executor._executor_loop_overlap()

    assert cache_reads == [cache, None]
    assert replacement_cache not in cache_reads
    assert request.py_request_id_release_notified
    assert executor.resource_manager.free_resources.call_count == 1
    assert request_id not in executor._response_channel.result_wait_queues
    assert executor._event_loop_completed


@pytest.mark.parametrize("overlap", [False, True])
def test_v1_pause_keeps_id_until_final_cleanup(
    monkeypatch: pytest.MonkeyPatch, overlap: bool
) -> None:
    executor = _loop_executor(monkeypatch)
    executor.dist.rank = 0
    executor.dist.tp_rank = 0
    executor.dist.cp_size = 1
    executor.dist.has_pp = False
    executor.executor_request_queue = ExecutorRequestQueue(
        dist=executor.dist,
        max_batch_size=4,
        enable_iter_perf_stats=True,
        batch_wait_timeout_ms=0,
    )
    request_id = 1 << 40

    new_request = partial(_request_with_id, request_id)

    assert executor.executor_request_queue.enqueue_request(new_request()) == request_id
    item = executor.executor_request_queue.request_queue.get_nowait()
    request = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )
    assert request.context_current_position == 0
    assert request.context_chunk_size == request.py_prompt_len == 3
    capture_batch = ScheduledRequests()
    capture_batch.context_requests_last_chunk = [request]
    route_capture = RouteCapture(rank=0)
    route_capture.prepare(capture_batch)
    assert route_capture._req_plen[request_id] == 3
    layout = route_capture._layout
    assert layout is not None
    assert layout == [(request_id, position) for position in range(3)]
    captured_routes = torch.tensor([[[3, 4]], [[5, 6]], [[7, 8]]], dtype=torch.int32)
    expected_routes = captured_routes.to(torch.int16).clone()
    route_capture.commit(captured_routes, layout)
    executor.model_engine.route_capture = route_capture
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    request.add_new_token(4, 0)
    executor.active_requests = [request]
    executor.max_input_len = 32
    executor.sampler = Mock()
    executor.draft_model_engine = None
    executor._disagg_pp_termination_handler = None
    executor._prefetched_request_ids = set()
    executor.gather_all_responses = False
    executor._response_channel = ResponseChannel()
    route = Mock()
    executor._response_channel.register([request_id], route)
    scheduled_batch = _scheduled_batch()
    scheduled_batch.paused_requests = [request]
    batches = iter([(scheduled_batch, None), (None, None)])
    executor._prepare_and_schedule_batch = lambda defer_gen_receives=False: next(batches)
    if overlap:
        executor._executor_events = None
        executor._execution_stream_loop_armed = False
        executor._defer_generation_only_release = False
        PyExecutor._executor_loop_overlap(executor)
    else:
        PyExecutor._executor_loop(executor)

    assert executor.active_requests == [request]
    assert request.state == LlmRequestState.CONTEXT_INIT
    assert not request.py_request_id_release_notified
    executor.resource_manager.free_resources.assert_called_once_with(request)
    executor.sampler.release_request.assert_called_once_with(request)
    assert executor._response_channel.result_wait_queues[request_id] is route
    captured_after_pause = route_capture.assemble(request_id)
    assert captured_after_pause is not None
    assert torch.equal(captured_after_pause, expected_routes)
    with pytest.raises(ValueError, match="already in use"):
        executor.executor_request_queue.enqueue_request(new_request())

    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    resumed_batch = ScheduledRequests()
    resumed_batch.generation_requests = [request]
    executor.resource_manager.prepare_resources(resumed_batch)
    executor._terminate_request(request)

    assert request.py_request_id_release_notified
    assert [call.args[0] for call in executor.resource_manager.free_resources.call_args_list] == [
        request,
        request,
    ]
    assert executor.sampler.release_request.call_count == 2
    assert request_id not in executor._response_channel.result_wait_queues
    assert route_capture.assemble(request_id) is None
    assert executor.executor_request_queue.enqueue_request(new_request()) == request_id


def test_executor_loop_pp_raises_explicit_fatal_on_last_rank(monkeypatch):
    executor = _loop_executor(monkeypatch)
    executor.dist = Mock(
        rank=0,
        pp_rank=1,
        pp_size=2,
        tp_size=1,
        cp_size=1,
        world_size=2,
        is_first_pp_rank=False,
        is_last_pp_rank=True,
    )
    executor.num_micro_batches = 1
    executor.micro_batches = [None]
    executor._pp_rebalance_drain_iters = None
    executor.pp_async_broadcast_sample_state = True
    executor._fetch_and_activate_new_requests = Mock(return_value=[])
    executor._handle_control_request = Mock()
    executor._pad_attention_dp_dummy_request = Mock()
    executor._pp_schedule_and_propagate = Mock(return_value=(_scheduled_batch(), [], None, None))
    executor._add_inflight_ids = Mock()
    executor.num_scheduled_requests = 0

    with pytest.raises(RuntimeError, match="last PP rank"):
        PyExecutor._executor_loop_pp(executor)

    executor._forward_step.assert_called_once()
    executor._sample_async.assert_not_called()


def test_pp_context_microbatch_keeps_id_until_resources_are_updated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StopWithBatchPending(Exception):
        pass

    executor = _loop_executor(monkeypatch)
    executor.dist = Mock(
        rank=0,
        pp_rank=0,
        pp_size=2,
        tp_size=1,
        cp_size=1,
        world_size=2,
        has_pp=True,
        is_first_pp_rank=True,
        is_last_pp_rank=False,
        next_pp_rank=1,
    )
    executor._is_kv_manager_v2 = True
    executor._can_pause_for_rebalance = Mock(return_value=False)
    executor._pp_rebalance_drain_iters = None
    executor._pending_recompute_pause_ids = set()
    executor._disagg_pp_termination_handler = None
    executor.num_micro_batches = 2
    executor.micro_batches = [None, None]
    executor.send_handles = [None, None]
    executor.send_expected_batch_num_handles = [None, None]
    executor.executed_batch_response_queue = queue.Queue()
    executor.unhandled_batch_counter = 0
    executor.pp_async_broadcast_sample_state = False
    executor.pp_multi_stream_sample = False
    executor.inflight_req_ids = ReqIdsSet()
    executor._fetch_and_activate_new_requests = Mock(side_effect=[[], StopWithBatchPending])
    executor._handle_control_request = Mock()
    executor._pad_attention_dp_dummy_request = Mock()
    executor._fail_scheduler_requests = Mock()
    executor._handle_dynamic_draft_len = Mock()
    executor._finalize_adp_dummy_allocation = Mock()
    executor._can_queue = Mock(return_value=(True, True))
    executor._prefetched_request_ids = set()
    executor._response_channel = ResponseChannel()
    executor.gather_all_responses = False
    executor.sampler = Mock()
    executor.draft_model_engine = None
    executor.canceled_req_ids = []
    executor.waiting_queue = FCFSWaitingQueue()
    executor.resource_manager.get_resource_manager.return_value = None
    executor.enable_joint_kv_cache_reuse = False
    executor.executor_request_queue = ExecutorRequestQueue(
        dist=executor.dist,
        max_batch_size=4,
        enable_iter_perf_stats=False,
        batch_wait_timeout_ms=0,
    )
    executor._pending_request_id_releases = []
    executor._cp_ready_request_id_releases = []
    executor._cp_retired_request_ids = {}
    request_id = 1 << 40

    new_request = partial(_request_with_id, request_id, 4)

    executor.executor_request_queue.enqueue_request(new_request())
    item = executor.executor_request_queue.request_queue.get_nowait()
    request = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )
    request.state = LlmRequestState.CONTEXT_INIT
    executor.active_requests = [request]
    executor._response_channel.register([request_id], Mock())
    batch = ScheduledRequests()
    batch.context_requests_chunking = [request]
    executor._pp_schedule_and_propagate = Mock(return_value=(batch, [], 0, False))
    executor._forward_step_inter_pp = Mock(
        return_value=SimpleNamespace(sampler_event=Mock(), device=None)
    )
    executor.kv_cache_manager = Mock()
    executor.kv_cache_manager.is_preemption_pending.return_value = False
    cached = object()
    caches = {request_id: cached}
    executor.resource_manager.free_resources.side_effect = lambda finished: caches.pop(
        finished.py_request_id, None
    )
    cache_reads = []
    executor.kv_cache_manager.update_context_resources.side_effect = (
        lambda scheduled: cache_reads.extend(
            caches.get(active.py_request_id) for active in scheduled.all_requests()
        )
    )

    with pytest.raises(StopWithBatchPending):
        executor._executor_loop_pp()

    pending_batch = executor.micro_batches[0]
    assert pending_batch is not None
    assert request_id not in executor.inflight_req_ids
    executor.canceled_req_ids.append(request_id)
    PyExecutor._handle_canceled_requests(executor)
    executor.active_requests.remove(request)
    executor._terminate_request(request)
    with pytest.raises(ValueError, match="already in use"):
        executor.executor_request_queue.enqueue_request(new_request())

    executor._handle_executed_batch(pending_batch)
    assert cache_reads == [None]
    with pytest.raises(ValueError, match="already in use"):
        executor.executor_request_queue.enqueue_request(new_request())
    executor.dist.cp_rank = executor.dist.tp_rank = 0
    executor.dist.cp_config = {}
    executor.dist.allgather.side_effect = lambda releases: [releases, [(request_id, None)]]
    executor._kv_load_tracker = Mock(enabled=False, begin_step=Mock(return_value=None))
    executor._kv_cache_capacity = 0
    executor.adp_router = SimpleNamespace(exclude_retiring_requests=False)

    def deliver_retirement_vote(*_args, **kwargs):
        if kwargs["request_id_vote_needed"]:
            executor._handle_special_queue_items(
                [RequestQueueItem(REQUEST_ID_RETIREMENT_VOTE_REQUEST_ID)]
            )

    executor._fetch_and_enqueue_requests = Mock(side_effect=deliver_retirement_vote)
    executor._cancel_queued_requests = Mock()
    executor._pop_from_waiting_queue = Mock(return_value=([], {}))
    executor.should_exclude_last_generation_logits = False
    executor.track_unique_tokens = True
    executor._num_embeddings = None
    executor.num_fetch_requests = 0
    assert executor._fetch_new_requests(executor.waiting_queue, []) == []
    assert executor._fetch_and_enqueue_requests.call_args.kwargs["request_id_vote_needed"] is True
    assert request_id not in executor._response_channel.result_wait_queues
    assert executor.executor_request_queue.enqueue_request(new_request()) == request_id


@pytest.mark.parametrize("peer_owned", [False, True], ids=["rank-zero", "adp-peer"])
def test_pp_shutdown_discards_unhandled_microbatch_and_retires_id(
    monkeypatch: pytest.MonkeyPatch,
    peer_owned: bool,
) -> None:
    executor = _loop_executor(monkeypatch)
    executor.dist = Mock(
        rank=int(peer_owned),
        pp_rank=0,
        pp_size=2,
        tp_size=2 if peer_owned else 1,
        cp_size=1,
        world_size=4 if peer_owned else 2,
        is_first_pp_rank=True,
        mapping=SimpleNamespace(pp_rank=0, cp_rank=0),
    )
    executor.enable_attention_dp = peer_owned
    assert executor._pp_rank_schedules()
    executor._pp_rebalance_drain_iters = None
    executor.num_micro_batches = 2
    executor.unhandled_batch_counter = 0
    executor._fetch_and_activate_new_requests = Mock(return_value=[])
    executor.disagg.has_retiring_gen_receives = False
    executor.waiting_queue = FCFSWaitingQueue()
    executor.canceled_req_ids = []
    executor._pending_request_id_releases = []
    executor._pending_pp_request_id_releases = []
    executor.gather_all_responses = False
    admitting_queue = ExecutorRequestQueue(
        dist=Mock(rank=0),
        max_batch_size=4,
        enable_iter_perf_stats=False,
        batch_wait_timeout_ms=0,
    )
    executor.executor_request_queue = (
        ExecutorRequestQueue(
            dist=executor.dist,
            max_batch_size=4,
            enable_iter_perf_stats=False,
            batch_wait_timeout_ms=0,
        )
        if peer_owned
        else admitting_queue
    )
    response_channel = ResponseChannel()
    executor._response_channel = ResponseChannel() if peer_owned else response_channel
    request_id = 1 << 40

    new_request = partial(_request_with_id, request_id, 4)

    admitting_queue.enqueue_request(new_request())
    item = admitting_queue.request_queue.get_nowait()
    request = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )
    route = Mock()
    response_channel.register([request_id], route)
    response = LlmResponse(request_id=request_id, client_id=17)
    staged_responses = response_channel.route([(request_id, response)])
    batch = ScheduledRequests()
    batch.context_requests_chunking = [request]
    executor.micro_batches = [SimpleNamespace(scheduled_requests=batch), None]
    executor.previous_batch = executor.micro_batches[0]
    executor._hold_overlap_request_ids(batch)
    executor._free_request_resources = Mock()
    executor._release_multimodal_resources = Mock()
    executor._do_terminate_request(request)

    assert executor._overlap_deferred_request_id_releases == {id(request): request}
    assert request_id in response_channel.result_wait_queues
    with pytest.raises(ValueError, match="already in use"):
        admitting_queue.enqueue_request(new_request())

    admitting_queue.enqueue_shutdown_request()
    if peer_owned:
        executor.executor_request_queue.enqueue_shutdown_request()
    shutdown_item = executor.executor_request_queue.request_queue.get_nowait()
    assert shutdown_item.is_shutdown_request
    executor._handle_special_queue_items([shutdown_item])
    assert executor.is_shutdown and not admitting_queue.active

    executor._executor_loop_pp()

    assert executor._event_loop_completed
    assert executor.micro_batches == [None, None]
    assert executor.previous_batch is None
    assert executor._overlap_request_id_holds == {}
    assert executor._overlap_deferred_request_id_releases == {}

    admitting_executor = executor if not peer_owned else object.__new__(PyExecutor)
    if peer_owned:
        assert executor._pending_pp_request_id_releases == [(request_id, None)]
        assert request_id in admitting_queue._inflight_request_ids
        assert request_id in response_channel.result_wait_queues
        admitting_executor.dist = SimpleNamespace(rank=0)
        admitting_executor._event_loop_completed = True
        admitting_executor.num_micro_batches = 0
    else:
        admitting_executor.send_handles = [None, None]
        admitting_executor.send_schedule_handles = [None, None]
        admitting_executor.send_expected_batch_num_handles = [None, None]

    admitting_executor.executor_request_queue = admitting_queue
    admitting_executor._response_channel = response_channel
    admitting_executor._staged_responses = staged_responses
    admitting_executor._staged_request_id_releases = []
    admitting_executor._intake_window = threading.Event()
    admitting_executor.shutdown_event = threading.Event()
    admitting_executor._executor_events = None
    admitting_executor._executor_loop_cleanup()

    assert admitting_executor.shutdown_event.is_set()
    assert admitting_executor._staged_responses == []
    assert response_channel.responses[request_id] == [response]
    route.put_response.remote.assert_called_once_with(response.client_id, response)
    assert request_id not in response_channel.result_wait_queues
    assert admitting_queue._inflight_request_ids == set()
    assert admitting_queue._remaining_request_ids == {}
    with pytest.raises(AssertionError, match="already been shutdown"):
        admitting_queue.enqueue_request(new_request())


def _response_gather_entries(executor):
    """Response-gather entries a pass makes besides the synced flush.

    Under attention DP both `_handle_responses` (via `_enqueue_responses`)
    and a direct `_enqueue_responses` call perform exactly one tp_gather,
    and collectives pair by call order across ranks.
    """
    return executor._handle_responses.call_count + executor._enqueue_responses.call_count


def test_executor_loop_failed_forward_keeps_response_gather_parity(monkeypatch):
    """A failed-forward pass must enter as many response gathers as a healthy one.

    Under attention DP a rank-local forward failure leaves batch_outputs None
    on one rank only; if that rank skips the `_handle_responses` gather while
    healthy ranks enter it, the TP group desynchronizes and later pairs an
    int payload against a response list (the fail-fast in _enqueue_responses).
    """
    healthy = _loop_executor(monkeypatch)
    healthy._forward_step = Mock(return_value={"logits": Mock()})
    PyExecutor._executor_loop(healthy)
    healthy._forward_step.assert_called_once()

    failed = _loop_executor(monkeypatch)  # its _forward_step returns None
    PyExecutor._executor_loop(failed)
    failed._forward_step.assert_called_once()
    failed._sample_async.assert_not_called()

    healthy_gathers = _response_gather_entries(healthy)
    failed_gathers = _response_gather_entries(failed)
    assert healthy_gathers == failed_gathers
    assert failed_gathers > 0
    # The synced flush is entered once per completed pass on both sides.
    assert (
        healthy._flush_pending_transfer_responses.call_count
        == failed._flush_pending_transfer_responses.call_count
    )


# ---------------------------------------------------------------------------
# First-chunk prefill failure must not publish unwritten V1 reuse blocks
# ---------------------------------------------------------------------------


def _error_executor() -> PyExecutor:
    """Executor shell exposing only what the non-ADP _handle_errors path touches."""
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor._error_budget = Mock()
    executor._fatal_error = None
    executor.enable_attention_dp = False
    executor.dist = Mock(world_size=1)
    executor._pending_transfer_responses = []
    executor._pending_response_terminations = []
    executor._transfer_held_failures = {}
    executor.kv_cache_transceiver = None
    executor._enqueue_responses = Mock()
    executor._terminate_request = Mock()
    executor._wait_for_model_engine_input_copy = Mock()
    return executor


def _failed_request(request_id, *, remaining, position):
    return SimpleNamespace(
        py_request_id=request_id,
        py_client_id=100 + request_id,
        context_remaining_length=remaining,
        context_current_position=position,
        state=None,
    )


def test_handle_errors_tags_first_chunk_prefill_failures_as_reuse_poisoned():
    executor = _error_executor()
    first_chunk = _failed_request(1, remaining=8, position=0)
    mid_context = _failed_request(2, remaining=4, position=4)
    generation = _failed_request(3, remaining=0, position=8)
    # The disagg coordinator's error path feeds TransferRequest objects
    # (no context_* attributes) through _handle_errors; tagging must not
    # raise on them and must leave them untagged.
    transfer_like = SimpleNamespace(py_request_id=4, py_client_id=104, state=None)
    requests = [first_chunk, mid_context, generation, transfer_like]
    executor.active_requests = list(requests)

    PyExecutor._handle_errors(
        executor,
        "forward failed",
        requests=requests,
        charge_budget=False,
    )

    # Only the request that never completed a context chunk wrote no KV.
    assert getattr(first_chunk, "py_kv_reuse_poisoned", False)
    assert not getattr(mid_context, "py_kv_reuse_poisoned", False)
    assert not getattr(generation, "py_kv_reuse_poisoned", False)
    assert not getattr(transfer_like, "py_kv_reuse_poisoned", False)


def _kv_cache_manager_shell():
    manager = object.__new__(KVCacheManager)
    manager.impl = Mock()
    manager._preprepared_dummy_request_ids = set()
    return manager


@pytest.mark.post_merge
def test_free_resources_releases_poisoned_request_without_reuse_store():
    """A poisoned release must advance the context cursor off position 0.

    The remove_sequence binding only accepts (request_id, LlmRequest, bool),
    so the no-store release is achieved by moving the cursor off 0 before
    the call: usable-token accounting then yields zero tokens and the legacy
    position-0 fallback -- which would publish unwritten blocks under the
    prompt's keys -- no longer applies.
    """
    manager = _kv_cache_manager_shell()
    positions_at_call = []
    manager.impl.remove_sequence.side_effect = lambda _req_id, req, _pin: positions_at_call.append(
        req.context_current_position
    )
    request = SimpleNamespace(
        py_request_id=7, py_kv_reuse_poisoned=True, context_current_position=0
    )

    KVCacheManager.free_resources(manager, request)

    # The binding's exact (request_id, LlmRequest, bool) signature is kept.
    manager.impl.remove_sequence.assert_called_once_with(7, request, False)
    assert positions_at_call == [1]


@pytest.mark.post_merge
def test_free_resources_keeps_reuse_store_for_untagged_requests():
    manager = _kv_cache_manager_shell()
    request = SimpleNamespace(py_request_id=7, context_current_position=0)

    KVCacheManager.free_resources(manager, request)

    manager.impl.remove_sequence.assert_called_once_with(7, request, False)
    # An untagged request keeps its cursor: a position-0 release with a real
    # completed prefill is the legacy fallback's intended territory.
    assert request.context_current_position == 0


# ---------------------------------------------------------------------------
# Error cleanup must not race pending input copies or in-flight KV transfers
# ---------------------------------------------------------------------------


def _transfer_executor():
    """_error_executor plus a disagg transceiver and transfer manager."""
    executor = _error_executor()
    executor.kv_cache_transceiver = Mock()
    executor.kv_cache_transceiver.has_inflight_transfer = Mock(return_value=False)
    executor.async_transfer_manager = Mock()
    executor.async_transfer_manager.requests_in_transfer = Mock(return_value={})
    return executor


def _gen_receive_request(request_id):
    request = _failed_request(request_id, remaining=0, position=8)
    request.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    return request


def test_handle_errors_waits_for_input_copy_before_terminating():
    """The input-copy wait must precede the frees.

    The engine's async input H2D copy reads host page metadata that the
    frees rewrite in place.
    """
    executor = _error_executor()
    order = []
    executor._wait_for_model_engine_input_copy = Mock(side_effect=lambda: order.append("wait"))
    executor._terminate_request = Mock(side_effect=lambda _req: order.append("terminate"))
    request = _failed_request(1, remaining=0, position=8)
    executor.active_requests = [request]

    PyExecutor._handle_errors(executor, "forward failed", requests=[request], charge_budget=False)

    assert order == ["wait", "terminate"]


def test_handle_errors_survives_a_failing_input_copy_wait():
    """A corrupted CUDA context makes the wait raise; cleanup must proceed."""
    executor = _error_executor()
    executor._wait_for_model_engine_input_copy = Mock(
        side_effect=RuntimeError("CUDA error: unspecified launch failure")
    )
    request = _failed_request(1, remaining=0, position=8)
    executor.active_requests = [request]

    PyExecutor._handle_errors(executor, "forward failed", requests=[request], charge_budget=False)

    executor._terminate_request.assert_called_once_with(request)


def test_handle_errors_parks_requests_with_pending_kv_receives():
    """A request with a pending KV receive is parked, not failed.

    The receive writes into the request's blocks with no pin; failing it
    immediately would free and reallocate them under the fabric.
    """
    executor = _transfer_executor()
    receiving = _gen_receive_request(1)
    computing = _failed_request(2, remaining=0, position=8)
    executor.active_requests = [receiving, computing]

    PyExecutor._handle_errors(executor, "forward failed", charge_budget=False)

    # The receiving request keeps its blocks, state, and active slot until the
    # transceiver lets go; the compute-phase request fails now.
    assert receiving.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    assert executor.active_requests == [receiving]
    assert len(executor._transfer_held_failures) == 1
    executor._terminate_request.assert_called_once_with(computing)
    (payload,) = executor._enqueue_responses.call_args.args
    assert [req_id for req_id, _ in payload] == [2]


def test_handle_errors_fails_pinned_sends_immediately():
    """A context send past start_transfer fails immediately.

    Its blocks are pinned, so the failure (and its error response) must not
    wait for the transfer; only the free is deferred, by
    _terminate_request's claim check.
    """
    executor = _transfer_executor()
    sending = _failed_request(3, remaining=0, position=8)
    sending.state = LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
    executor.async_transfer_manager.requests_in_transfer.return_value = {3: sending}
    executor.active_requests = [sending]

    PyExecutor._handle_errors(executor, "forward failed", charge_budget=False)

    assert not executor._transfer_held_failures
    assert executor.active_requests == []
    executor._terminate_request.assert_called_once_with(sending)
    (payload,) = executor._enqueue_responses.call_args.args
    assert [req_id for req_id, _ in payload] == [3]


def test_sweep_fails_parked_request_after_receive_completes():
    executor = _transfer_executor()
    receiving = _gen_receive_request(1)
    executor.active_requests = [receiving]
    PyExecutor._handle_errors(executor, "forward failed", charge_budget=False)
    assert executor._transfer_held_failures

    # Still receiving: the sweep must not touch it.
    PyExecutor._sweep_transfer_held_failures(executor)
    executor._terminate_request.assert_not_called()

    receiving.state = LlmRequestState.GENERATION_IN_PROGRESS
    PyExecutor._sweep_transfer_held_failures(executor)

    assert not executor._transfer_held_failures
    assert executor.active_requests == []
    executor._terminate_request.assert_called_once_with(receiving)
    (payload,) = executor._enqueue_responses.call_args.args
    assert [req_id for req_id, _ in payload] == [1]


def test_sweep_drops_requests_terminated_elsewhere():
    executor = _transfer_executor()
    gone = _gen_receive_request(1)
    executor._transfer_held_failures[id(gone)] = (gone, "forward failed")
    executor.active_requests = []

    PyExecutor._sweep_transfer_held_failures(executor)

    assert not executor._transfer_held_failures
    executor._terminate_request.assert_not_called()
    executor._enqueue_responses.assert_not_called()


def test_fatal_error_flushes_parked_failures():
    """A fatal error fails parked requests with everything else.

    The executor exits instead of reusing blocks, so the hold no longer
    applies and the requests must not be stranded.
    """
    executor = _transfer_executor()
    receiving = _gen_receive_request(1)
    executor.active_requests = [receiving]
    PyExecutor._handle_errors(executor, "forward failed", charge_budget=False)
    assert executor._transfer_held_failures

    executor._error_budget.consume.return_value = True
    executor._error_budget.budget = 0.0
    executor.is_shutdown = False
    executor.waiting_queue = []
    raw_queue = Mock()
    raw_queue.empty.return_value = True
    executor.executor_request_queue = Mock()
    executor.executor_request_queue.get_request_queue.return_value = raw_queue

    PyExecutor._handle_errors(executor, "device lost")

    assert not executor._transfer_held_failures
    assert executor.active_requests == []
    executor._terminate_request.assert_called_once_with(receiving)


def _terminating_executor():
    """Executor shell exposing only what _terminate_request touches."""
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor._is_kv_manager_v2 = False
    executor.kv_cache_transceiver = Mock()
    executor.async_transfer_manager = Mock()
    executor._disagg_pp_termination_handler = None
    executor._do_terminate_request = Mock()
    executor._pending_transfer_responses = []
    executor._pending_response_terminations = []
    return executor


def test_terminate_request_defers_free_while_transfer_holds_a_claim():
    """V1 with a transceiver defers the free while a claim is held.

    A request still in the async transfer manager must not be freed;
    end_transfer pops the claim and the release path re-enters
    _terminate_request, which would otherwise double-free.
    """
    executor = _terminating_executor()
    request = SimpleNamespace(
        py_request_id=7,
        is_dummy_request=False,
        py_request_id_release_notified=False,
        py_request_termination_requested=False,
        py_request_terminated=False,
        py_request_resources_released=False,
        py_request_pp_termination_agreed=False,
    )
    executor.async_transfer_manager.requests_in_transfer.return_value = {7: request}

    PyExecutor._terminate_request(executor, request)
    executor._do_terminate_request.assert_not_called()

    # The claim is gone (end_transfer popped it): the re-entry frees.
    executor.async_transfer_manager.requests_in_transfer.return_value = {}
    PyExecutor._terminate_request(executor, request)
    executor._do_terminate_request.assert_called_once_with(request)
