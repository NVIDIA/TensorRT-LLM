# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of opt-in disaggregated context scheduling and KV commit order."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from _torch.disaggregation.fake_dist import FakeDistGroup

from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
    CONTROL_REQUEST_ID,
    ExecutorRequestQueue,
    RequestQueueItem,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse
from tensorrt_llm._torch.pyexecutor.py_executor import (
    EARLY_HOST_WORK_ENV,
    OVERLAP_CTX_FINISH_FIRST_ENV,
    PyExecutor,
)
from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
from tensorrt_llm._torch.pyexecutor.sampler.sampler_features import SamplerEvent
from tensorrt_llm.bindings.executor import Request, SamplingConfig

pytestmark = pytest.mark.cpu_only

_RECORDED = (
    "_wait_for_model_engine_input_copy",
    "_update_request_states",
    "_update_v2_context_resources",
    "_update_requests",
    "_apply_sample_results",
    "_update_v2_generation_resources",
    "_send_kv_async",
    "_handle_responses",
)


@pytest.fixture
def engine():
    """The modules the loop tests import."""
    from tensorrt_llm._torch.disaggregation.orchestration import coordinator
    from tensorrt_llm._torch.pyexecutor import py_executor
    from tensorrt_llm._torch.pyexecutor.scheduler import scheduler

    return py_executor, coordinator, scheduler


def _batch(engine, num_contexts: int, *, num_gen: int = 0, adp_dummy: bool = False):
    batch = engine[2].ScheduledRequests()
    for _ in range(num_contexts):
        batch.append_context_request(
            SimpleNamespace(
                is_last_context_chunk=True,
                is_attention_dp_dummy=False,
                is_context_only_request=True,
            )
        )
    gen_reqs = [
        SimpleNamespace(is_last_context_chunk=False, is_attention_dp_dummy=False)
        for _ in range(num_gen)
    ]
    if adp_dummy:
        gen_reqs.append(SimpleNamespace(is_last_context_chunk=False, is_attention_dp_dummy=True))
    batch.generation_requests = gen_reqs
    return batch


def _executor(
    monkeypatch,
    engine,
    calls: list,
    batch,
    *,
    v2: bool,
    attention_dp: bool = False,
    forward_outputs=None,
    sample_state=None,
):
    py_executor, coordinator, _ = engine
    for target in ("torch.cuda.set_device", "cudart.cudaSetDevice", "CUASSERT"):
        monkeypatch.setattr(f"{py_executor.__name__}.{target}", Mock())

    executor = object.__new__(py_executor.PyExecutor)
    executor._disagg_coordinator = coordinator.NoopDisaggCoordinator()
    executor.device_id = 0
    profiler = MagicMock()
    profiler.__enter__.return_value = Mock()
    executor._profiler = Mock(return_value=profiler)
    executor.hang_detector = MagicMock()
    executor.enable_iter_perf_stats = False
    executor.enable_kv_cache_events = False
    executor.enable_attention_dp = attention_dp
    executor.enable_kv_pool_rebalance = False
    executor.is_benchmark_disagg = False
    executor.iter_counter = 0
    executor._resource_governor_enabled = False
    executor._is_kv_manager_v2 = v2
    executor.enable_joint_kv_cache_reuse = True
    executor._mm_encoder_item_scheduling_enabled = False
    executor._is_warmup = False
    executor.is_shutdown = False
    executor.dist = SimpleNamespace(world_size=1)
    executor.kv_cache_transceiver = None
    executor.kv_connector_manager = None
    executor.guided_decoder = None
    executor.capturable_guided_decoder = None
    executor.drafter = None
    executor.speculation_gate = None
    executor.dwdp_manager = None
    executor.dense_dwdp_manager = None
    executor.active_requests = []
    executor._early_host_work = False
    executor._fatal_error = None
    executor.control_requests = []
    executor.executor_request_queue = SimpleNamespace(batch_wait_timeout_ms=0)
    executor._enqueue_early_context_requests = lambda: calls.append("intake")
    executor.perf_manager = MagicMock(enabled=False)
    executor.perf_manager.create_timing_events.return_value = (None, None, None)
    executor.resource_manager = MagicMock()
    executor.resource_manager.resource_managers = {}
    executor.model_engine = MagicMock()

    passes = iter([(batch, None), (None, None)])
    executor._prepare_and_schedule_batch = lambda: next(passes)
    executor._check_benchmark_disagg_gate = Mock(return_value=(True, False))
    executor._can_pause_for_rebalance = Mock(return_value=False)
    executor._can_queue = Mock(return_value=(True, False))
    executor._kv_connector_start_batch = Mock(return_value=(True, False))
    executor._step_scope = MagicMock()
    executor._forward_step = Mock(return_value=forward_outputs)
    executor._sample_async = Mock(return_value=sample_state)
    executor._enqueue_responses = Mock()
    for name in (
        "_terminate_recompute_paused_requests",
        "_pause_recompute_paused_requests",
        "_terminate_requests",
        "_pause_requests",
        "_release_unused_connector_reservations",
        "_prepare_disagg_gen_transmission_complete",
        "_handle_dynamic_draft_len",
        "_maybe_record_hang_diagnostic_phase",
        "_revert_gen_alloc",
        "_finalize_adp_dummy_allocation",
        "_commit_kv_cache_stats",
        "_maybe_prefetch_next_iter_mm_encoders",
        "_handle_guided_decoder_errors",
        "_handle_nonfinite_logits",
        "_merge_pending_transfer_responses",
        "_handle_canceled_requests",
        "_kv_connector_terminate_requests",
        "_flush_pending_transfer_responses",
        "_flush_iter_stats_synced",
    ):
        setattr(executor, name, Mock())

    def recorder(name, result=None):
        def record(*args, **kwargs):
            calls.append(name)
            return result

        return record

    for name in _RECORDED:
        setattr(executor, name, recorder(name, [] if name == "_handle_responses" else None))
    return executor


@pytest.mark.parametrize(
    "enabled,v2,gen,wait,expected",
    [
        (True, True, False, 0, ["wait_copy", "advance", "commit", "intake", "apply", "gen"]),
        (True, True, False, 1, ["wait_copy", "advance", "commit", "apply", "gen"]),
        (False, True, False, 0, ["advance", "update", "commit", "gen"]),
        (True, True, True, 0, ["advance", "update", "commit", "gen"]),
        (False, False, False, 0, ["advance", "update"]),
    ],
)
def test_context_order(monkeypatch, engine, enabled, v2, gen, wait, expected):
    calls = []
    ex = _executor(
        monkeypatch,
        engine,
        calls,
        _batch(engine, 1, num_gen=int(gen)),
        v2=v2,
        forward_outputs={"logits": None},
        sample_state=SimpleNamespace(sampler_event=None),
    )
    ex._early_host_work = enabled
    ex.executor_request_queue.batch_wait_timeout_ms = wait
    PyExecutor._executor_loop(ex)
    labels = dict(
        zip(
            _RECORDED,
            ["wait_copy", "advance", "commit", "update", "apply", "gen", "send", "respond"],
            strict=True,
        )
    )
    assert [labels.get(c, c) for c in calls] == [*expected, "send", "respond"]


@pytest.mark.parametrize(
    "case", ["forward", "sample", "mixed", "mixed_fatal", "success_mixed_fatal"]
)
def test_early_step_failure(monkeypatch: pytest.MonkeyPatch, engine: tuple, case: str) -> None:
    group = FakeDistGroup(world_size=2, tp_size=2)
    calls = [[], []]
    workers = [
        _executor(monkeypatch, engine, calls[rank], _batch(engine, 1), v2=True) for rank in range(2)
    ]

    def run(rank: int) -> bool:
        ex = workers[rank]
        ex.dist = group.rank(rank)
        ex._early_host_work = True
        ex._handle_errors = Mock()
        succeeds = case == "success_mixed_fatal" or (case == "mixed" and rank == 1)
        if case == "sample" or succeeds:
            ex._forward_step.return_value = {"logits": None}
        if succeeds:
            ex._sample_async.return_value = SimpleNamespace(sampler_event=None)
        if case in ("mixed_fatal", "success_mixed_fatal") and rank == 1:
            ex._fatal_error = RuntimeError("fatal")
        if case in ("mixed", "success_mixed_fatal"):
            with pytest.raises(RuntimeError, match="step outcome"):
                ex._executor_loop()
        else:
            ex._executor_loop()
            assert ex._event_loop_completed
            assert (ex._fatal_error is not None) == (case == "mixed_fatal")
        if case == "mixed_fatal" and rank == 0:
            ex._handle_errors.assert_called_once_with(str(ex._fatal_error), charge_budget=False)
        else:
            ex._handle_errors.assert_not_called()
        ex._forward_step.assert_called_once()
        assert ex._sample_async.called == (case == "sample" or succeeds)
        return not calls[rank]

    assert group.run(run) == [True, True]


def test_failed_sampling_does_not_send_or_update_generation(monkeypatch, engine):
    calls = []
    ex = _executor(
        monkeypatch,
        engine,
        calls,
        _batch(engine, 1),
        v2=True,
        forward_outputs={"logits": None},
        sample_state=SimpleNamespace(sampler_event=None),
    )
    ex._early_host_work = True
    ex._apply_sample_results = Mock(side_effect=RuntimeError("sample failure"))
    ex._error_budget = Mock()
    ex._error_budget.consume.return_value = False
    ex._handle_errors = Mock()
    ex._executor_loop()
    ex._handle_errors.assert_called_once()
    assert "_send_kv_async" not in calls
    assert "_update_v2_generation_resources" not in calls


def _worker(dist, *, overlap=False):
    ex = object.__new__(PyExecutor)
    ex.dist = dist
    ex.kv_cache_transceiver = SimpleNamespace(pipeline_transfer_enabled=False)
    ex.kv_connector_manager = None
    ex.enable_attention_dp = False
    ex._is_kv_manager_v2 = True
    ex.llm_args = SimpleNamespace(env_overrides={"TRTLLM_DISAGG_ROLE": "context"})
    ex.disable_overlap_scheduler = not overlap
    return ex


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize(
    "mode",
    [
        "enabled",
        "disabled",
        "v1",
        "adp",
        "generation",
        "connector",
        "pipelined",
        "pp",
        "no_transfer",
    ],
)
def test_worker_eligibility(monkeypatch, overlap, mode):
    for name in (EARLY_HOST_WORK_ENV, OVERLAP_CTX_FINISH_FIRST_ENV):
        monkeypatch.setenv(name, "0" if mode == "disabled" else "1")
    ex = _worker(SimpleNamespace(rank=0, pp_size=2 if mode == "pp" else 1), overlap=overlap)
    ex._is_kv_manager_v2 = mode != "v1"
    ex.enable_attention_dp = mode == "adp"
    if mode == "generation":
        ex.llm_args.env_overrides["TRTLLM_DISAGG_ROLE"] = "generation"
    if mode == "connector":
        ex.kv_connector_manager = object()
    if mode == "pipelined":
        ex.kv_cache_transceiver.pipeline_transfer_enabled = True
    if mode == "no_transfer":
        ex.kv_cache_transceiver = None
    ex._configure_disagg_overlap_switches()
    assert ex._early_host_work == (mode == "enabled" and not overlap)
    assert ex._overlap_ctx_finish_first == (mode == "enabled" and overlap)


@pytest.mark.parametrize("cp", [False, True])
@pytest.mark.parametrize("invalid", [None, EARLY_HOST_WORK_ENV, OVERLAP_CTX_FINISH_FIRST_ENV])
def test_startup_vote_includes_disabled_and_invalid_ranks(monkeypatch, cp, invalid):
    import threading

    from tensorrt_llm._torch.pyexecutor import py_executor

    group = FakeDistGroup(world_size=2, tp_size=1 if cp else 2, cp_size=2 if cp else 1)
    local = threading.local()

    def switch(name):
        if local.rank == 1 and name == invalid:
            raise ValueError(name)
        return local.rank == 0

    monkeypatch.setattr(py_executor, "env_switch", switch)

    def run(rank):
        local.rank = rank
        ex = _worker(group.rank(rank))
        ex.dist.pp_size = 1
        if invalid:
            with pytest.raises(ValueError, match="Invalid"):
                ex._configure_disagg_overlap_switches()
        else:
            ex._configure_disagg_overlap_switches()
        return (ex._early_host_work, ex._overlap_ctx_finish_first)

    assert group.run(run) == [(False, False)] * 2


def test_early_intake_keeps_cancellation_and_control_order():
    ex = _worker(SimpleNamespace(rank=0, pp_size=1, world_size=2))
    ex.request_accumulated = []
    ex.executor_request_queue = ExecutorRequestQueue(ex.dist, 8, False, 0)
    ex.gather_all_responses = False
    ex.canceled_req_ids = [1]
    ex.request_broadcaster = Mock()
    ex.request_broadcaster.broadcast.side_effect = lambda items, **kwargs: items
    received = []
    ex.waiting_queue = SimpleNamespace(add_requests=received.extend)
    raw = ex.executor_request_queue.get_request_queue()
    assert (
        ex.executor_request_queue.enqueue_request(
            Request(
                input_token_ids=[1],
                max_tokens=2,
                sampling_config=SamplingConfig(),
                disagg_request_id=1,
            )
        )
        == 1
    )
    cancel, control, last = (
        RequestQueueItem(1, is_canceled_request=True),
        RequestQueueItem(CONTROL_REQUEST_ID),
        RequestQueueItem(2),
    )
    for item in (cancel, control, last):
        raw.put(item)
    ex._enqueue_early_context_requests()
    (first,) = received
    assert first.id == 1 and first.is_normal_request
    assert ex.executor_request_queue.has_dispatched_request_ids()
    assert ex.canceled_req_ids == []
    assert received == [first]
    assert ex.request_accumulated == [cancel, control, last]

    peer = _worker(SimpleNamespace(rank=1, pp_size=1, world_size=2))
    peer.gather_all_responses = True
    peer.canceled_req_ids = []
    peer._staged_responses = []
    peer._response_channel = ResponseChannel()
    peer._response_channel.deliver(
        [(1, LlmResponse(1, error_msg="old", client_id=1, ends_sequence_group=True), None)]
    )
    peer.request_broadcaster = Mock()
    peer.request_broadcaster.broadcast.return_value = [first]
    peer_received = []
    peer.waiting_queue = SimpleNamespace(add_requests=peer_received.extend)
    peer._enqueue_early_context_requests()
    current = LlmResponse(1, client_id=1)
    peer._response_channel.deliver([(1, current, None)])
    assert peer_received == [first]
    assert peer._response_channel.responses[1][-1] is current

    raw.put(RequestQueueItem(3))
    ex._enqueue_early_context_requests()
    assert received == [first] and raw.get_nowait().id == 3


def test_sampler_wait_is_idempotent_only_after_success():
    event = Mock()
    event.query.return_value = False
    side = Mock()
    side.query.return_value = False
    side.synchronize.side_effect = [RuntimeError("side stream"), None]
    completion = SamplerEvent(cuda_event=event, side_stream_event=side)
    with pytest.raises(RuntimeError, match="side stream"):
        completion.synchronize()
    completion.synchronize()
    completion.synchronize()
    assert side.synchronize.call_count == 2


def test_context_failure_precedes_normal_publication(engine):
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState

    coord = object.__new__(engine[1].DisaggTransferCoordinator)
    coord._enable_attention_dp = False
    coord._pending_ctx_transfer_failures = {17}
    req = SimpleNamespace(request_id=17, py_disaggregated_params=None, state=None)
    coord._registry = SimpleNamespace(active_requests=lambda: [req])
    coord._check_transfer_errors = Mock()
    coord.apply_pending_context_failures()
    assert req.state == LlmRequestState.DISAGG_TRANS_ERROR
    coord.apply_pending_context_failures()
    coord._check_transfer_errors.assert_called_once()


def test_torch_dist_cp_and_tp_cp_allgather_int64_prefer_cpu_uses_cpu_pg(monkeypatch):
    """TorchDist.cp_allgather_int64 and tp_cp_allgather_int64 with prefer_cpu=True gather on
    the subgroup CPU process groups without invoking _cuda_obj_pg or CUDA staging."""
    import torch.distributed as torch_dist

    from tensorrt_llm._torch.distributed.communicator import TorchDist

    seen_groups = []

    class _FakePG:
        def __init__(self, name: str, size: int):
            self.name = name
            self._size = size

        def size(self) -> int:
            return self._size

    def _fake_all_gather(rows, vec, group=None):
        seen_groups.append((group.name, vec.device.type, vec.tolist()))
        for idx, row in enumerate(rows):
            row.copy_(vec + idx)

    monkeypatch.setattr(torch_dist, "all_gather", _fake_all_gather)

    td = object.__new__(TorchDist)
    td.mapping = SimpleNamespace(
        tp_size=2,
        cp_size=2,
        tp_group_pg=_FakePG("tp_cpu", 2),
        cp_group_pg=_FakePG("cp_cpu", 2),
    )
    td._cuda_obj_pg = MagicMock(
        side_effect=AssertionError("prefer_cpu=True must not touch _cuda_obj_pg")
    )
    td._cuda_allgather_cpu_tensor = MagicMock(
        side_effect=AssertionError("prefer_cpu=True must not stage on CUDA")
    )

    cp_out = TorchDist.cp_allgather_int64(td, [1, 0], prefer_cpu=True)
    assert cp_out.tolist() == [[1, 0], [2, 1]]
    assert seen_groups == [("cp_cpu", "cpu", [1, 0])]

    seen_groups.clear()
    tp_cp_out = TorchDist.tp_cp_allgather_int64(td, [3, 4], prefer_cpu=True)
    assert tp_cp_out.shape == (4, 2)
    assert [name for name, _, _ in seen_groups] == ["cp_cpu", "tp_cpu"]
    assert all(dev == "cpu" for _, dev, _ in seen_groups)
    td._cuda_obj_pg.assert_not_called()
    td._cuda_allgather_cpu_tensor.assert_not_called()
