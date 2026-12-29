# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host contracts for uniform conditional-disaggregation execution across ADP ranks."""

from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from _torch.pyexecutor.kv_cache.test_kv_cache_v2_scheduler import (
    make_ctx_request,
    make_disagg_request,
    make_filtered_request,
    make_gen_request,
    make_kv_cache_manager,
    make_scheduler,
)

from tensorrt_llm._torch.pyexecutor import py_executor as executor_module
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import DecoderCudaGraphs
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    ADPRouter,
    DefaultADPRouter,
    RankState,
    WorkAwareADPRouter,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import (
    MultimodalScheduler,
    RemoteTailPhase,
    RequestScheduler,
    ScheduledRequests,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm.llmapi.llm_args import AttentionDpConfig

pytestmark = pytest.mark.cpu_only


def _make_executor() -> PyExecutor:
    executor = PyExecutor.__new__(PyExecutor)
    executor.enable_attention_dp = True
    executor.inflight_req_ids = set()
    executor._remote_tail_phase = RemoteTailPhase.NONE
    executor.model_engine = SimpleNamespace(
        _dspark_confidence_enabled=False,
        cuda_graph_runner=SimpleNamespace(padding_dummy_requests={0: object()}),
    )
    executor.scheduler = Mock()
    executor.scheduler.is_request_in_schedulable_state.side_effect = lambda request: (
        request.state
        in (
            LlmRequestState.ENCODER_INIT,
            LlmRequestState.CONTEXT_INIT,
            LlmRequestState.GENERATION_IN_PROGRESS,
        )
    )
    return executor


def _phase_request(
    request_id: int, state: LlmRequestState, *, dummy: bool = False
) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id, py_request_id=request_id, state=state, is_dummy=dummy
    )


def _make_generation_request(request_id: int) -> LlmRequest:
    # Real state predicates are essential to exercising the deadlock guard.
    request = LlmRequest(
        request_id=request_id,
        max_new_tokens=16,
        input_tokens=[1, 2],
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    assert request.is_generation_in_progress_state
    assert not request.is_generation_to_complete_state
    return request


@pytest.mark.parametrize("phase", list(RemoteTailPhase))
def test_deferred_generation_waits_for_next_phase_vote(phase: RemoteTailPhase) -> None:
    manager = make_kv_cache_manager()
    scheduler = make_scheduler(manager)
    scheduler._DEADLOCK_STALL_ITERS = 2
    generation = _make_generation_request(1)
    generation.py_batch_idx = 7
    # CONTEXT/NONE defer decode work; DECODE/MIXED defer a late arrival.
    frozen_generation_ids = (
        frozenset() if phase in (RemoteTailPhase.DECODE, RemoteTailPhase.MIXED) else frozenset({1})
    )
    scheduler.set_remote_tail_phase(phase, frozenset(), frozen_generation_ids)

    for _ in range(scheduler._DEADLOCK_STALL_ITERS + 2):
        deferred = scheduler.schedule_request([generation], set())

        assert not deferred.context_requests
        assert not deferred.generation_requests
        assert generation.py_batch_idx is None
        assert scheduler._stalled_schedules == 0
    manager.try_allocate_generation.assert_not_called()
    manager.suspend_request.assert_not_called()

    scheduler.set_remote_tail_phase(RemoteTailPhase.DECODE, frozenset(), frozenset({1}))
    resumed = scheduler.schedule_request([generation], set())

    assert resumed.generation_requests == [generation]
    manager.try_allocate_generation.assert_called_once_with(generation)


@pytest.mark.parametrize("phase", [None, RemoteTailPhase.DECODE])
@pytest.mark.parametrize("progress", ["inflight_request", "inflight_peer", "complete"])
def test_deadlock_guard_preserves_inflight_and_complete_exclusions(
    phase: RemoteTailPhase | None, progress: str
) -> None:
    manager = make_kv_cache_manager(try_allocate_generation_fn=lambda request: False)
    scheduler = make_scheduler(manager, enable_recompute_pause=False)
    generation = _make_generation_request(1)
    manager.kv_cache_map[generation.py_request_id].is_active = False
    if phase is not None:
        scheduler.set_remote_tail_phase(phase, frozenset(), frozenset({1}))
    inflight_ids = set()
    if progress == "complete":
        generation.state = LlmRequestState.GENERATION_TO_COMPLETE
    else:
        inflight_ids.add(1 if progress == "inflight_request" else 2)

    result = scheduler.schedule_request([generation], inflight_ids)

    assert not result.context_requests
    assert not result.generation_requests
    if progress == "inflight_peer":
        manager.try_allocate_generation.assert_called_once_with(generation)
        assert scheduler._stalled_schedules == 1
    else:
        manager.try_allocate_generation.assert_not_called()
        assert scheduler._stalled_schedules == 0
    manager.suspend_request.assert_not_called()


@pytest.mark.parametrize("phase", [None, RemoteTailPhase.DECODE])
def test_eligible_generation_kv_exhaustion_fails_stalled_request(
    phase: RemoteTailPhase | None,
) -> None:
    manager = make_kv_cache_manager(try_allocate_generation_fn=lambda request: False)
    scheduler = make_scheduler(manager, enable_recompute_pause=False)
    scheduler._DEADLOCK_STALL_ITERS = 2
    generation = _make_generation_request(1)
    # Already suspended: allocation cannot succeed, and self-eviction cannot
    # release any more pages. No in-flight work can free capacity either.
    manager.kv_cache_map[generation.py_request_id].is_active = False
    active = [generation]
    if phase is not None:
        scheduler.set_remote_tail_phase(phase, frozenset(), frozenset({1}))
        # The late arrival must neither mask the deadlock nor inflate its count.
        active.append(_make_generation_request(2))

    first = scheduler.schedule_request(active, set())
    assert not first.context_requests
    assert not first.generation_requests
    assert scheduler._stalled_schedules == 1
    manager.try_allocate_generation.assert_called_once_with(generation)

    second = scheduler.schedule_request(active, set())

    assert second.failed_requests == [generation]
    assert scheduler._stalled_schedules == 0
    assert manager.try_allocate_generation.call_count == 2
    manager.try_allocate_generation.assert_called_with(generation)
    manager.suspend_request.assert_not_called()


@pytest.mark.parametrize("remote_mode", ["source", "destination"])
def test_non_adp_blocked_remote_tail_allows_generation_progress(remote_mode) -> None:
    manager = make_kv_cache_manager(prepare_context_fn=lambda req, reuse_limit=None: False)
    scheduler = make_scheduler(manager, max_num_tokens=128, enable_recompute_pause=False)
    scheduler._DEADLOCK_STALL_ITERS = 2
    replay = make_ctx_request(1, 64)
    replay.py_csa2_remote_tail_mode = remote_mode
    generation = _make_generation_request(2)
    assert scheduler.remote_tail_phase is None

    for _ in range(scheduler._DEADLOCK_STALL_ITERS + 2):
        result = scheduler.schedule_request([replay, generation], set())
        assert not result.context_requests
        assert result.generation_requests == [generation]
        assert scheduler._stalled_schedules == 0

    manager.prepare_context.side_effect = lambda req, reuse_limit=None: True
    replay.context_remaining_length = 64
    resumed = scheduler.schedule_request([replay], set())
    assert resumed.context_requests == [replay]
    assert not resumed.generation_requests


@pytest.mark.parametrize("phase", list(RemoteTailPhase))
def test_frozen_phase_filters_before_kv_work_and_keeps_transfer_admission(
    phase: RemoteTailPhase,
) -> None:
    manager = make_kv_cache_manager()
    scheduler = make_scheduler(manager, max_num_tokens=256)
    context = make_ctx_request(1, context_remaining_length=128)
    context.py_csa2_remote_tail_mode = "destination"
    generation = _make_generation_request(2)
    generation.py_batch_idx = 7
    late_context = make_ctx_request(3, context_remaining_length=128)
    late_context.py_csa2_remote_tail_mode = "destination"
    late_generation = _make_generation_request(4)
    late_generation.py_batch_idx = 8
    transfer = make_disagg_request(5)
    terminal = make_filtered_request(6, LlmRequestState.GENERATION_TO_COMPLETE.value)
    scheduler.set_remote_tail_phase(phase, frozenset({1}), frozenset({2}))

    result = scheduler.schedule_request(
        [late_context, late_generation, context, generation, transfer, terminal], set()
    )

    expected_contexts = (
        [context] if phase in (RemoteTailPhase.CONTEXT, RemoteTailPhase.MIXED) else []
    )
    expected_generations = (
        [generation] if phase in (RemoteTailPhase.DECODE, RemoteTailPhase.MIXED) else []
    )
    assert result.context_requests == expected_contexts
    assert result.generation_requests == expected_generations
    assert result.fitting_disagg_gen_init_requests == [transfer]
    manager.prepare_disagg_gen_init.assert_called_once_with(transfer)
    deferred = [late_context, late_generation]
    if not expected_contexts:
        deferred.append(context)
    if not expected_generations:
        deferred.append(generation)
        assert generation.py_batch_idx is None
    assert late_generation.py_batch_idx is None
    for cache_call in manager.mock_calls:
        assert not any(argument is request for argument in cache_call.args for request in deferred)


def test_category_changes_and_late_transfer_activation_wait_for_next_vote() -> None:
    manager = make_kv_cache_manager()
    scheduler = make_scheduler(manager)
    executor = _make_executor()
    ready_context = _phase_request(1, LlmRequestState.CONTEXT_INIT)
    ready_generation = _phase_request(2, LlmRequestState.GENERATION_IN_PROGRESS)
    transferring = _phase_request(3, LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS)
    context_ids, generation_ids = executor._snapshot_remote_tail_phase_work(
        [ready_context, ready_generation, transferring]
    )
    assert context_ids == frozenset({1})
    assert generation_ids == frozenset({2})
    # A request may change category or finish its transfer after the collective.
    active = [
        _make_generation_request(1),
        make_ctx_request(2, context_remaining_length=128),
        make_ctx_request(3, context_remaining_length=128),
    ]
    phases = (RemoteTailPhase.CONTEXT, RemoteTailPhase.DECODE, RemoteTailPhase.MIXED)
    for phase in phases:
        scheduler.set_remote_tail_phase(phase, context_ids, generation_ids)
        result = scheduler.schedule_request(active, set())
        assert not result.context_requests
        assert not result.generation_requests
    # Each scheduling pass releases the completion gate once and touches no cache.
    assert manager.mock_calls == [call.begin_completion_admission(active)] * len(phases)


def test_disabled_phase_preserves_existing_request_selection() -> None:
    scheduler = make_scheduler(make_kv_cache_manager())
    requests = [make_ctx_request(1, 128), make_gen_request(2)]
    assert scheduler._filter_remote_tail_phase_requests(requests) is requests


def test_phase_snapshot_excludes_inflight_dummy_and_unready_requests() -> None:
    executor = _make_executor()
    executor.inflight_req_ids = {4}
    requests = [
        _phase_request(1, LlmRequestState.CONTEXT_INIT),
        _phase_request(2, LlmRequestState.ENCODER_INIT),
        _phase_request(3, LlmRequestState.GENERATION_IN_PROGRESS),
        _phase_request(4, LlmRequestState.CONTEXT_INIT),
        _phase_request(5, LlmRequestState.GENERATION_IN_PROGRESS, dummy=True),
        _phase_request(6, LlmRequestState.DISAGG_GENERATION_INIT),
        _phase_request(7, LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS),
        _phase_request(8, LlmRequestState.GENERATION_TO_COMPLETE),
    ]
    assert executor._snapshot_remote_tail_phase_work(requests) == (
        frozenset({1, 2}),
        frozenset({3}),
    )


def test_phase_consensus_admits_busy_categories_including_idle_ranks() -> None:
    executors = [_make_executor() for _ in range(3)]
    states = [
        RankState(rank=0, num_context_requests=2),
        RankState(rank=1, num_generation_requests=3),
        RankState(rank=2),
    ]
    local_ids = [
        (frozenset({1, 2}), frozenset()),
        (frozenset(), frozenset({3, 4, 5})),
        (frozenset(), frozenset()),
    ]
    for _ in range(2):
        for executor, (context_ids, generation_ids) in zip(executors, local_ids):
            executor._select_remote_tail_phase(states, context_ids, generation_ids)
            assert executor._remote_tail_phase is RemoteTailPhase.MIXED
            assert isinstance(executor.scheduler, Mock)
            executor.scheduler.set_remote_tail_phase.assert_called_with(
                RemoteTailPhase.MIXED, context_ids, generation_ids
            )
    for executor in executors:
        executor._select_remote_tail_phase([RankState(rank=0)], frozenset(), frozenset())
        assert executor._remote_tail_phase is RemoteTailPhase.NONE


@pytest.mark.parametrize(
    "contexts,generations,expected",
    [
        (1, 0, RemoteTailPhase.CONTEXT),
        (0, 1, RemoteTailPhase.DECODE),
        (1, 1, RemoteTailPhase.MIXED),
        (0, 0, RemoteTailPhase.NONE),
    ],
)
def test_phase_consensus_uses_ready_categories_not_total_active_requests(
    contexts: int,
    generations: int,
    expected: RemoteTailPhase,
) -> None:
    executor = _make_executor()
    executor._select_remote_tail_phase(
        [
            RankState(
                rank=0,
                num_active_requests=100,
                num_context_requests=contexts,
                num_generation_requests=generations,
            )
        ],
        frozenset(),
        frozenset(),
    )
    assert executor._remote_tail_phase is expected


@pytest.mark.parametrize(
    "sizes,idle,expected",
    [
        ([[2, 2], [1, 0]], True, (True, False)),
        ([[2, 2], [1, 0]], False, (True, True)),
        ([[1, 0], [1, 0]], True, (False, False)),
        ([[2, 2], [0, 0]], False, (False, True)),
    ],
)
def test_queue_requires_execution_rows_and_some_uncancelled_semantic_work(
    sizes: list[list[int]],
    idle: bool,
    expected: tuple[bool, bool],
) -> None:
    executor = _make_executor()
    executor._enable_remote_tail_adp = True
    executor.dist = Mock(tp_size=2)
    executor.dist.tp_allgather_int64.return_value = torch.tensor(sizes)
    batch = ScheduledRequests()
    batch.attention_dp_phase = RemoteTailPhase.DECODE
    batch.is_attention_dp_phase_idle = idle
    if not idle:
        batch.generation_requests = [object(), object()]

    assert executor._can_queue(batch) == expected
    executor.dist.tp_allgather_int64.assert_called_once_with([1, 0] if idle else [2, 2])


@pytest.mark.parametrize("local_reservation_lost", [False, True])
def test_queue_reports_lost_execution_reservation_collectively(
    local_reservation_lost: bool,
) -> None:
    executor = _make_executor()
    executor._enable_remote_tail_adp = True
    executor.dist = Mock(tp_size=2)
    if local_reservation_lost:
        executor.model_engine.cuda_graph_runner.padding_dummy_requests.clear()
    executor.dist.tp_allgather_int64.return_value = torch.tensor([[1, 0], [-1, 2]])
    batch = ScheduledRequests()
    batch.is_attention_dp_phase_idle = True

    with pytest.raises(RuntimeError, match="at least one rank"):
        executor._can_queue(batch)
    executor.dist.tp_allgather_int64.assert_called_once_with(
        [-1, 0] if local_reservation_lost else [1, 0]
    )


@pytest.mark.parametrize("reservation_survives", [False, True])
def test_rebalance_reserves_execution_row_before_resuming_real_requests(
    reservation_survives: bool,
) -> None:
    executor = _make_executor()
    executor._enable_remote_tail_adp = True
    executor._read_kv_cache_capacity = Mock(return_value={})
    real = SimpleNamespace(py_request_id=1)
    dummy = SimpleNamespace(py_request_id=2)
    executor.active_requests = [real]
    runner = Mock()
    runner.padding_dummy_requests = {0: dummy}
    runner.secondary_padding_dummy_requests = {}
    executor.model_engine.cuda_graph_runner = runner
    manager = Mock()
    executor.kv_cache_manager = manager
    active_ids = {1, 2}
    resume_order = []
    manager.is_request_active.side_effect = lambda request_id: request_id in active_ids
    manager.suspend_request.side_effect = lambda request: active_ids.remove(request.py_request_id)

    def resume(request: SimpleNamespace) -> bool:
        resume_order.append(request.py_request_id)
        if request is dummy and not reservation_survives:
            return False
        active_ids.add(request.py_request_id)
        return True

    def adjust() -> None:
        assert not active_ids

    manager.resume_request.side_effect = resume
    manager.impl.adjust.side_effect = adjust
    executor.dist = Mock()
    executor.dist.tp_allgather.return_value = [reservation_survives, True]
    if reservation_survives:
        executor._rebalance_kv_pools_now()
        assert resume_order == [2, 1]
        assert active_ids == {1, 2}
    else:
        with pytest.raises(RuntimeError, match="execution row on every rank"):
            executor._rebalance_kv_pools_now()
        assert resume_order == [2]
        assert not active_ids
    manager.impl.adjust.assert_called_once()
    executor.dist.tp_allgather.assert_called_once_with(reservation_survives)
    runner.release_padding_dummy.assert_not_called()
    assert runner.padding_dummy_requests[0] is dummy


@pytest.mark.parametrize(
    "phase", [RemoteTailPhase.CONTEXT, RemoteTailPhase.DECODE, RemoteTailPhase.MIXED]
)
@pytest.mark.parametrize("draft_len", [0, 5])
def test_idle_execution_reuses_retained_row_without_changing_semantic_batch(
    phase: RemoteTailPhase,
    draft_len: int,
) -> None:
    dummies = {0: object(), 5: object()}
    dummy = dummies[draft_len]
    runner = SimpleNamespace(padding_dummy_requests=dummies.copy())
    graphs = SimpleNamespace(cuda_graph_runner=runner)
    semantic_batch = ScheduledRequests()
    semantic_batch.attention_dp_phase = phase
    semantic_batch.is_attention_dp_phase_idle = True

    for _ in range(2):
        execution_batch = DecoderCudaGraphs.attention_dp_execution_batch(
            graphs, semantic_batch, draft_len
        )
        assert execution_batch is not semantic_batch
        assert execution_batch.generation_requests == [dummy]
        assert execution_batch.attention_dp_phase is phase
        assert execution_batch.is_attention_dp_phase_idle
        assert execution_batch.can_run_cuda_graph is (phase is not RemoteTailPhase.CONTEXT)
        assert semantic_batch.batch_size == 0
        assert not semantic_batch.added_inflight_req_ids
    assert runner.padding_dummy_requests == dummies


def test_idle_execution_refuses_missing_row_or_nonempty_semantic_batch() -> None:
    graphs = SimpleNamespace(cuda_graph_runner=SimpleNamespace(padding_dummy_requests={}))
    batch = ScheduledRequests()
    batch.is_attention_dp_phase_idle = True
    with pytest.raises(RuntimeError, match="execution row for draft length 0 is missing"):
        DecoderCudaGraphs.attention_dp_execution_batch(graphs, batch)
    for bucket in (batch.generation_requests, batch.encoder_requests):
        bucket.append(object())
        with pytest.raises(ValueError, match="semantically empty"):
            DecoderCudaGraphs.attention_dp_execution_batch(graphs, batch)
        bucket.clear()


@pytest.mark.parametrize("idle", [False, True])
def test_semantic_outputs_hide_execution_row_and_preserve_retained_graph_outputs(
    idle: bool,
) -> None:
    batch = ScheduledRequests()
    batch.is_attention_dp_phase_idle = idle
    logits = torch.arange(7, dtype=torch.float32).reshape(1, 7)
    outputs = {"logits": logits, "hidden_states": object()}
    restored = DecoderRunner._restore_attention_dp_semantic_outputs(batch, outputs)
    assert restored["logits"].shape == ((0, 7) if idle else (1, 7))
    assert outputs["logits"] is logits
    assert outputs["logits"].shape == (1, 7)
    assert restored["hidden_states"] is outputs["hidden_states"]
    assert (restored is outputs) is not idle
    if not idle:
        assert DecoderCudaGraphs.attention_dp_execution_batch(object(), batch) is batch


def test_context_phase_disables_graph_for_real_work_and_idle_rows() -> None:
    batch = ScheduledRequests()
    assert batch.attention_dp_phase is None
    assert not batch.is_attention_dp_phase_idle
    assert batch.can_run_cuda_graph
    batch.context_requests_last_chunk = [object()]
    assert not batch.can_run_cuda_graph
    batch.context_requests_last_chunk.clear()
    batch.generation_requests = [object()]
    batch.attention_dp_phase = RemoteTailPhase.CONTEXT
    assert not batch.can_run_cuda_graph
    batch.attention_dp_phase = RemoteTailPhase.DECODE
    assert batch.can_run_cuda_graph
    batch.attention_dp_phase = RemoteTailPhase.MIXED
    assert batch.can_run_cuda_graph
    batch.context_requests_last_chunk = [object()]
    assert not batch.can_run_cuda_graph


def _make_startup_executor() -> PyExecutor:
    executor = _make_executor()
    executor._enable_remote_tail_adp = False
    executor.enable_attention_dp = True
    executor.kv_cache_transceiver = object()
    executor.kv_cache_manager = SimpleNamespace(is_estimating_kv_cache=False)
    executor.resource_manager = object()
    executor.max_beam_width = 1
    executor.dist = SimpleNamespace(pp_size=1, cp_size=1)
    executor.scheduler = make_scheduler(make_kv_cache_manager())
    executor.model_engine.model = SimpleNamespace(
        model=SimpleNamespace(disagg_remote_tail_replay=True, disagg_context_only=False)
    )
    executor.model_engine.spec_config = None
    dummy = object()
    executor.model_engine.cuda_graph_runner = SimpleNamespace(
        enabled=True,
        padding_enabled=True,
        padding_dummy_requests={0: dummy},
        _get_or_create_padding_dummy=Mock(return_value=dummy),
    )
    return executor


@pytest.mark.parametrize("with_connector", [False, True])
@pytest.mark.parametrize("has_transceiver", [False, True])
@pytest.mark.parametrize("context_only", [False, True])
def test_constructor_initializes_remote_tail_adp_before_starting_worker(
    monkeypatch: pytest.MonkeyPatch, has_transceiver: bool, context_only: bool, with_connector: bool
) -> None:
    """Exercise constructor ordering without pre-populating executor attributes.

    With a connector whose ranks share prefixes and work-aware routing on, the
    executor must hand that connector to the router factory, which then builds
    WorkAwareADPRouter.
    """
    scheduler = make_scheduler(make_kv_cache_manager())
    assert isinstance(scheduler, KVCacheV2Scheduler)
    _start_adp_executor(monkeypatch, scheduler, has_transceiver, context_only, with_connector)


def _start_adp_executor(
    monkeypatch: pytest.MonkeyPatch,
    scheduler: RequestScheduler,
    has_transceiver: bool,
    context_only: bool,
    with_connector: bool = False,
    transfer_probe: Callable[[LlmRequest], bool] | None = None,
) -> PyExecutor:
    connector = (
        SimpleNamespace(shares_prefixes_across_ranks=True, capacity_only=False)
        if with_connector
        else None
    )
    attention_dp_config = (
        AttentionDpConfig(enable_work_aware_routing=True) if with_connector else None
    )
    if with_connector:
        # Its checks need a KVCacheManagerV2; the router is built before it runs.
        monkeypatch.setattr(PyExecutor, "_maybe_init_kv_connector_manager", lambda _self: None)
    events = []
    in_execution_stream = False
    stream = SimpleNamespace(wait_stream=Mock())

    @contextmanager
    def stream_scope(_stream):
        nonlocal in_execution_stream
        in_execution_stream = True
        try:
            yield
        finally:
            in_execution_stream = False

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", stream_scope)
    monkeypatch.setattr(executor_module, "distributed_warmup_guard", lambda *_: nullcontext())
    monkeypatch.setattr(executor_module, "ExecutorRequestQueue", Mock())
    monkeypatch.setattr(executor_module, "mpi_disabled", lambda: True)
    monkeypatch.setattr(PyExecutor, "_set_global_steady_clock_offset", lambda _self: None)
    monkeypatch.setattr(PyExecutor, "_emit_initial_stats", lambda _self: None)
    monkeypatch.setenv("TRTLLM_GPU_KEEPALIVE", "0")

    manager = SimpleNamespace(
        is_estimating_kv_cache=False,
        event_buffer_max_size=0,
        enable_block_reuse=False,
        tokens_per_block=128,
        get_kv_cache_stats=lambda: SimpleNamespace(max_num_blocks=0),
        get_max_resource_count=lambda: 0,
    )
    resource_manager = SimpleNamespace(
        resource_managers={ResourceManagerType.KV_CACHE_MANAGER: manager}
    )
    transceiver = (
        SimpleNamespace(
            get_status_dump=Mock(),
            reads_unique_tokens=False,
            set_queued_request_lookup=Mock(),
            set_execution_stream=lambda stream: False,
            has_inflight_transfer=transfer_probe,
        )
        if has_transceiver
        else None
    )
    dist = SimpleNamespace(
        rank=0,
        tp_rank=0,
        tp_size=4,
        world_size=4,
        pp_size=1,
        cp_size=1,
        mapping=object(),
        barrier=Mock(),
        allgather=Mock(return_value=[None] * 4),
    )
    dummy = object()
    runner = SimpleNamespace(enabled=False, padding_enabled=True, padding_dummy_requests={})

    def warmup(resources):
        assert resources is resource_manager and in_execution_stream
        events.append("warmup")
        runner.enabled = True
        runner.padding_dummy_requests[0] = dummy

    def reserve(resources, draft_len):
        assert resources is resource_manager and draft_len == 0
        assert events == ["warmup"] and in_execution_stream
        events.append("reserve")
        return runner.padding_dummy_requests[0]

    runner._get_or_create_padding_dummy = Mock(side_effect=reserve)
    engine = SimpleNamespace(
        enable_attention_dp=True,
        spec_config=None,
        is_spec_decode=False,
        enable_in_graph_sampling=False,
        enable_overlap_headroom=False,
        mm_encoder_item_scheduling_enabled=isinstance(scheduler, MultimodalScheduler),
        mm_encoder_collective_required=False,
        spec_decode_fast_paths=False,
        uses_torch_compile=False,
        cuda_graph_config=None,
        moe_load_balancer=None,
        cuda_graph_runner=runner,
        model=SimpleNamespace(
            model=SimpleNamespace(
                disagg_remote_tail_replay=True,
                disagg_context_only=context_only,
            )
        ),
        llm_args=SimpleNamespace(
            max_stats_len=1,
            max_num_tokens=32,
            print_iter_log=False,
            enable_iter_perf_stats=False,
            enable_iter_req_stats=False,
            iter_perf_stats_interval=1,
            stream_interval=1,
            return_perf_metrics=False,
            attention_dp_config=attention_dp_config,
            kv_connector_config=None,
            batch_wait_timeout_ms=0,
            batch_wait_timeout_iters=0,
            batch_wait_max_tokens_ratio=0,
            executor_runtime_config=None,
            enable_client_io_during_gpu_wait=False,
        ),
        get_max_num_sequences=lambda: 8,
        warmup=warmup,
        warmup_scope=nullcontext,
    )
    should_enable = has_transceiver and not context_only

    def start_worker(executor):
        assert executor.kv_cache_transceiver is transceiver
        assert executor.scheduler is scheduler and executor.adp_router.dist is dist
        assert executor.kv_cache_manager is manager
        assert executor._enable_remote_tail_adp is should_enable
        assert not executor.is_warmup and not in_execution_stream
        assert executor.active_requests == []
        assert runner.padding_dummy_requests[0] is dummy
        events.append("start_worker")

    monkeypatch.setattr(PyExecutor, "start_worker", start_worker)
    # The router factory must receive the executor's connector manager; a
    # missing keyword is invisible to every router test.
    real_create = ADPRouter.create
    seen_create_kwargs = {}

    def recording_create(**kwargs):
        seen_create_kwargs.update(kwargs)
        return real_create(**kwargs)

    monkeypatch.setattr(ADPRouter, "create", recording_create)
    executor = PyExecutor(
        resource_manager,
        scheduler,
        engine,
        SimpleNamespace(warmup=lambda model_engine: None),
        dist,
        max_num_sequences=8,
        kv_cache_transceiver=transceiver,
        kv_connector_manager=connector,
    )
    assert "kv_connector_manager" in seen_create_kwargs
    assert seen_create_kwargs["kv_connector_manager"] is connector
    assert type(executor.adp_router) is (WorkAwareADPRouter if with_connector else DefaultADPRouter)
    assert executor.kv_cache_transceiver is transceiver
    assert events == (
        ["warmup", "reserve", "start_worker"] if should_enable else ["warmup", "start_worker"]
    )
    assert runner._get_or_create_padding_dummy.call_count == int(should_enable)
    return executor


@pytest.mark.parametrize("wrapped", [False, True], ids=["plain", "multimodal"])
def test_context_only_preemption_protects_busy_requests(
    monkeypatch: pytest.MonkeyPatch, wrapped: bool
) -> None:
    monkeypatch.setenv("TLLM_V2_CTX_ONLY_PREEMPTION", "1")
    inner = make_scheduler(make_kv_cache_manager(), enable_recompute_pause=False)
    assert isinstance(inner, KVCacheV2Scheduler) and inner._ctx_only_preempt
    scheduler = inner
    if wrapped:
        scheduler = MultimodalScheduler(
            inner,
            max_batch_size=1,
            max_num_tokens=4,
            encoder_cache=Mock(),
            get_item_cache_keys=Mock(),
            bytes_per_encoder_embedding=4,
            retain_cache_entries=False,
        )
    sending, held = [make_ctx_request(i, 100, is_first_context_chunk=False) for i in (1, 2)]
    sending.is_context_only_request = held.is_context_only_request = True
    inflight = {sending.py_request_id}
    executor = _start_adp_executor(
        monkeypatch,
        scheduler,
        has_transceiver=True,
        context_only=True,
        transfer_probe=lambda request: request.py_request_id in inflight,
    )
    batch = ScheduledRequests()
    batch.append_context_request(held)
    executor._report_unprocessed_context(executor_module.BatchState(batch, Mock()))
    assert not inner._is_ctx_only_victim(sending)
    assert not inner._is_ctx_only_victim(held)

    executor._report_unprocessed_context(None)
    assert inner._is_ctx_only_victim(held)
    assert not inner._is_ctx_only_victim(sending)
    inflight.clear()
    assert inner._is_ctx_only_victim(sending)


@pytest.mark.parametrize("draft_len", [0, 5])
def test_final_startup_reserves_idle_row_without_admitting_a_request(draft_len: int) -> None:
    executor = _make_startup_executor()
    if draft_len:
        executor.model_engine.spec_config = SimpleNamespace(
            spec_dec_mode=SimpleNamespace(is_dspark=lambda: True),
            draft_is_embedded_in_target=True,
            is_linear_tree=True,
            max_draft_len=draft_len,
        )
    executor.active_requests = []
    executor._initialize_remote_tail_adp()
    assert executor._enable_remote_tail_adp
    assert executor.active_requests == []
    assert executor.model_engine.cuda_graph_runner._get_or_create_padding_dummy.call_args_list == [
        call(executor.resource_manager, length) for length in range(draft_len + 1)
    ]


def test_estimation_does_not_reserve_idle_execution_resources() -> None:
    executor = _make_startup_executor()
    executor.kv_cache_manager.is_estimating_kv_cache = True
    executor._initialize_remote_tail_adp()
    assert not executor._enable_remote_tail_adp
    executor.model_engine.cuda_graph_runner._get_or_create_padding_dummy.assert_not_called()


@pytest.mark.parametrize("unsupported", ["graphs", "padding", "beam", "speculation", "scheduler"])
def test_startup_rejects_unsupported_execution_contracts(unsupported: str) -> None:
    executor = _make_startup_executor()
    runner = executor.model_engine.cuda_graph_runner
    if unsupported == "graphs":
        runner.enabled = False
    elif unsupported == "padding":
        runner.padding_enabled = False
    elif unsupported == "beam":
        executor.max_beam_width = 2
    elif unsupported == "speculation":
        executor.model_engine.spec_config = SimpleNamespace(
            spec_dec_mode=SimpleNamespace(is_dspark=lambda: False)
        )
    else:
        executor.scheduler = object()
    with pytest.raises(ValueError, match="padded decode CUDA graphs"):
        executor._initialize_remote_tail_adp()
    assert not executor._enable_remote_tail_adp
    runner._get_or_create_padding_dummy.assert_not_called()


def test_startup_reports_missing_idle_reservation() -> None:
    executor = _make_startup_executor()
    executor.model_engine.cuda_graph_runner._get_or_create_padding_dummy.return_value = None
    with pytest.raises(RuntimeError, match="padding request for draft length 0 at startup"):
        executor._initialize_remote_tail_adp()
    assert not executor._enable_remote_tail_adp


def test_rank_state_appends_forward_counts_without_changing_legacy_stats() -> None:
    state = RankState(
        rank=3, num_active_requests=8, num_context_requests=2, num_generation_requests=4
    )
    state.iter_stats.has_iter_stats = 1
    state.iter_stats.iter_stats_iter = 9
    state.iter_stats.num_context_requests = 7
    payload = state.serialize()
    assert RankState.deserialize(payload) == state
    legacy = RankState.deserialize(
        [
            state.rank,
            state.num_active_requests,
            state.num_active_tokens,
            state.num_retiring_requests,
            state.num_pending_new_requests,
            *state.iter_stats.serialize(),
        ]
    )
    assert legacy.iter_stats == state.iter_stats
    assert legacy.num_context_requests == legacy.num_generation_requests == 0
    short_legacy = RankState.deserialize([3, 8])
    assert short_legacy.num_context_requests == short_legacy.num_generation_requests == 0
