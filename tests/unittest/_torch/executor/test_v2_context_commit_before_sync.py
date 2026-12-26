# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where the non-overlap executor loop commits a context batch's V2 KV.

The input-copy fence runs before ``_update_request_states`` (which may close V2
ADP dummy caches) and ``_commit_ctx_kv_before_sync`` commits context KV before
``_update_requests`` waits for the forward, as the overlap loop already does;
the generation update stays after ``_update_requests``.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

pytestmark = pytest.mark.cpu_only

_RECORDED = (
    "_wait_for_model_engine_input_copy",
    "_update_request_states",
    "_update_v2_context_resources",
    "_update_requests",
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
            SimpleNamespace(is_last_context_chunk=True, is_attention_dp_dummy=False)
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


def test_loop_issues_the_context_commit_before_the_forward_wait(monkeypatch, engine) -> None:
    calls = []
    executor = _executor(
        monkeypatch,
        engine,
        calls,
        _batch(engine, 1),
        v2=True,
        forward_outputs={"logits": None},
        sample_state=object(),
    )

    engine[0].PyExecutor._executor_loop(executor)

    assert calls == [
        "_wait_for_model_engine_input_copy",
        "_update_request_states",
        "_update_v2_context_resources",
        "_update_requests",
        "_update_v2_generation_resources",
        "_send_kv_async",
        "_handle_responses",
    ]


def test_loop_without_context_requests_skips_the_commit_and_the_input_wait(
    monkeypatch, engine
) -> None:
    calls = []
    executor = _executor(
        monkeypatch,
        engine,
        calls,
        _batch(engine, 0, num_gen=1),
        v2=True,
        forward_outputs={"logits": None},
        sample_state=object(),
    )
    executor._can_queue.return_value = (True, True)

    engine[0].PyExecutor._executor_loop(executor)

    assert calls == [
        "_update_request_states",
        "_update_requests",
        "_update_v2_generation_resources",
        "_send_kv_async",
        "_handle_responses",
    ]


def test_loop_with_v2_adp_fences_only_when_adp_dummy_or_context_present(
    monkeypatch, engine
) -> None:
    """Under V2 + ADP:
    - a generation-only batch with an ADP padding dummy fences input copy before state update;
    - a real-only generation batch without any ADP dummy skips the extra host synchronization."""
    calls_dummy = []
    ex_dummy = _executor(
        monkeypatch,
        engine,
        calls_dummy,
        _batch(engine, 0, num_gen=1, adp_dummy=True),
        v2=True,
        attention_dp=True,
        forward_outputs={"logits": None},
        sample_state=object(),
    )
    engine[0].PyExecutor._executor_loop(ex_dummy)
    assert calls_dummy == [
        "_wait_for_model_engine_input_copy",
        "_update_request_states",
        "_update_requests",
        "_update_v2_generation_resources",
        "_send_kv_async",
        "_handle_responses",
    ]

    calls_real = []
    ex_real = _executor(
        monkeypatch,
        engine,
        calls_real,
        _batch(engine, 0, num_gen=1, adp_dummy=False),
        v2=True,
        attention_dp=True,
        forward_outputs={"logits": None},
        sample_state=object(),
    )
    engine[0].PyExecutor._executor_loop(ex_real)
    assert calls_real == [
        "_update_request_states",
        "_update_requests",
        "_update_v2_generation_resources",
        "_send_kv_async",
        "_handle_responses",
    ]


def test_loop_with_the_v1_kv_manager_keeps_its_sequence(monkeypatch, engine) -> None:
    calls = []
    executor = _executor(
        monkeypatch,
        engine,
        calls,
        _batch(engine, 1),
        v2=False,
        forward_outputs={"logits": None},
        sample_state=object(),
    )

    engine[0].PyExecutor._executor_loop(executor)

    assert calls == [
        "_update_request_states",
        "_update_requests",
        "_send_kv_async",
        "_handle_responses",
    ]


@pytest.mark.parametrize("fail_stage", ["forward", "sample"])
def test_loop_skips_update_and_send_when_forward_or_sample_fails(
    monkeypatch, engine, fail_stage: str
) -> None:
    calls = []
    executor = _executor(
        monkeypatch,
        engine,
        calls,
        _batch(engine, 1),
        v2=True,
        forward_outputs=None if fail_stage == "forward" else {"logits": None},
        sample_state=None if fail_stage == "sample" else object(),
    )

    engine[0].PyExecutor._executor_loop(executor)

    assert "_wait_for_model_engine_input_copy" not in calls
    assert "_update_request_states" not in calls
    assert "_update_v2_context_resources" not in calls
    assert "_update_requests" not in calls
    assert "_send_kv_async" not in calls
    if fail_stage == "forward":
        executor._enqueue_responses.assert_called_once_with([])
    else:
        # Recoverable sample_async failure with early host work disabled skips
        # _update_requests(None) and _send_kv_async while keeping response/reap parity.
        assert "_handle_responses" in calls


def test_commit_before_sync_logs_its_witness_once_and_updates_all_v2_managers(
    monkeypatch, engine
) -> None:
    calls = []
    executor = _executor(monkeypatch, engine, calls, _batch(engine, 1), v2=True)
    seen = []
    monkeypatch.setattr(
        engine[0].logger, "info_once", lambda *msg, key: seen.append((" ".join(msg), key))
    )

    engine[0].PyExecutor._commit_ctx_kv_before_sync(executor, _batch(engine, 2))
    engine[0].PyExecutor._commit_ctx_kv_before_sync(executor, _batch(engine, 0))

    assert calls == ["_wait_for_model_engine_input_copy", "_update_v2_context_resources"]
    assert seen == [
        (
            "V2 context KV commit issued before the step sync",
            "ctx_kv_before_sync",
        )
    ]

    # Verify _update_v2_context_resources fans out to self, draft, and cross managers.
    kv_mgr = SimpleNamespace(update_context_resources=Mock())
    draft_mgr = SimpleNamespace(update_context_resources=Mock())
    cross_mgr = SimpleNamespace(update_context_resources=Mock())
    executor.kv_cache_manager = kv_mgr
    executor.draft_kv_cache_manager = draft_mgr
    executor.resource_manager = SimpleNamespace(
        get_resource_manager=lambda key: (
            cross_mgr if key == engine[0].ResourceManagerType.CROSS_KV_CACHE_MANAGER else None
        )
    )
    batch = _batch(engine, 1)
    engine[0].PyExecutor._update_v2_context_resources(executor, batch)
    kv_mgr.update_context_resources.assert_called_once_with(batch)
    draft_mgr.update_context_resources.assert_called_once_with(batch)
    cross_mgr.update_context_resources.assert_called_once_with(batch)


def test_loop_peer_failure_syncs_sampler_event_before_teardown(monkeypatch, engine) -> None:
    """When a peer fails forward/sampling under _early_host_work, _executor_loop forwards
    sample_state to _early_host_work_before_wait so sampler_event.synchronize() completes
    before _handle_errors releases sampler state or sequence slots."""
    calls = []
    order = []
    sample_state = SimpleNamespace(
        sampler_event=SimpleNamespace(synchronize=lambda: order.append("sampler_sync"))
    )
    executor = _executor(
        monkeypatch,
        engine,
        calls,
        _batch(engine, 1),
        v2=True,
        forward_outputs={"logits": None},
        sample_state=sample_state,
    )
    executor._early_host_work = True
    executor.dist = SimpleNamespace(rank=0, world_size=2, tp_size=2, cp_size=1)
    executor._fatal_error = None
    executor.control_requests = []
    executor._allgather_model_parallel_status = lambda payload: [payload, (False, False, False)]
    executor._handle_errors = lambda msg, *, charge_budget=True: order.append(
        ("handle_errors", charge_budget)
    )
    monkeypatch.setattr(engine[0].PyExecutor, "should_stop_processing", property(lambda _s: False))

    engine[0].PyExecutor._executor_loop(executor)

    assert order == ["sampler_sync", ("handle_errors", False)]
    assert "_update_requests" not in calls
    assert "_send_kv_async" not in calls
