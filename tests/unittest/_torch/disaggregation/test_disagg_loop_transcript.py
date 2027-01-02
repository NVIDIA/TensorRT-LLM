# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-iteration transcript of communication boundaries in each executor loop.

Each test drives one idle iteration (nothing schedulable) followed by shutdown
through a real loop body on a single rank and pins the sequence of coordinator
calls plus the executor-owned ADP-synchronized flushes. This protects the call
points against being dropped or reordered while disagg logic moves into the
coordinator; a changed sequence is a review signal, not necessarily a bug.

Rank symmetry is checked only in the narrow form that fits one process: the
first and a non-first PP rank must issue the same collective-sensitive calls in
the same order during an idle iteration. Rank skew inside the coordinator is
covered by the FakeDist tests (test_disagg_coordinator_progress.py); real
multi-process blocking semantics only by multi-GPU E2E. Regular disagg PP
termination advances from executed-batch handling and, when no batch executed,
from the idle-iteration step that also flushes buffered responses; the handler
itself is absent here (nothing is pending in these iterations), so its calls
belong to executed-batch and lifecycle transcripts, which do not exist yet.
"""

import inspect
import queue
import threading
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from test_common.interface_checks import verify_instance

from tensorrt_llm._torch.disaggregation.kv_cache_transceiver import (
    CtxTransferStatus,
    GenTransferStatus,
)
from tensorrt_llm._torch.disaggregation.orchestration.coordinator import (
    DisaggTransferCoordinator,
    NoopDisaggCoordinator,
)
from tensorrt_llm._torch.pyexecutor.disagg_adapter import (
    PyExecutorEffects,
    PyExecutorRequestRegistry,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.py_executor import BatchState, PyExecutor
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import (
    ScheduledRequests,
    SerializableSchedulerOutput,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheEventManager

pytestmark = pytest.mark.cpu_only

# Coordinator entry points that run a rank-consensus collective. Maintained by
# hand as entry points move.
_COLLECTIVE_COORDINATOR_CALLS = {
    "handle_errors_synced",  # dist.allreduce / tp_allgather under ADP
    "prepare_context_schedulable",  # transceiver.prepare_context_requests consensus
    "poll_gen_transfers",  # gen transfer status consensus
    "poll_progress_when_idle",  # ctx transfer status consensus
    "align_gen_admission_across_cp",  # cp_allgather of the admitted gen-init ids
    "receive_gen_init",  # async receive polls gen status consensus
    "start_deferred_gen_receives",  # async receive polls gen status consensus
    "reap_context_sends",  # ctx transfer status consensus
    "handle_timeouts_synced",  # tp_allgather_int64 under ADP
}
# Executor-owned per-iteration collectives that must stay in lockstep with the
# coordinator calls under ADP.
_COLLECTIVE_EXECUTOR_EVENTS = {
    "flush_pending_transfer_responses",  # tp_gather in _enqueue_responses
}
_COLLECTIVE_SENSITIVE = _COLLECTIVE_COORDINATOR_CALLS | _COLLECTIVE_EXECUTOR_EVENTS


def _entry_points() -> list:
    return sorted(
        name
        for name, member in inspect.getmembers(
            DisaggTransferCoordinator, predicate=inspect.isfunction
        )
        if not name.startswith("_")
    )


def _recording_coordinator(calls: list) -> DisaggTransferCoordinator:
    coordinator = NoopDisaggCoordinator()
    for name in _entry_points():

        def record(*args, _name=name, **kwargs):
            calls.append((_name, *args, *(f"{key}={value}" for key, value in kwargs.items())))

        setattr(coordinator, name, record)

    def admit(fitting):
        calls.append(("admit", fitting))
        return fitting, False

    def align_gen_admission_across_cp(admitted):
        calls.append(("align_gen_admission_across_cp", admitted))
        return admitted

    coordinator.admit = admit
    coordinator.align_gen_admission_across_cp = align_gen_admission_across_cp
    return coordinator


def _collective_calls(calls: list) -> list:
    return [call for call in calls if call[0] in _COLLECTIVE_SENSITIVE]


def _idle_executor(monkeypatch, calls: list) -> PyExecutor:
    """Bare executor whose first iteration schedules nothing and whose second
    iteration observes shutdown. Executor-owned helpers are stubbed; the loop
    bodies and the communication boundaries are real call sites."""
    for target in ("torch.cuda.set_device", "cudart.cudaSetDevice", "CUASSERT"):
        monkeypatch.setattr(f"tensorrt_llm._torch.pyexecutor.py_executor.{target}", Mock())

    executor = object.__new__(PyExecutor)
    executor.model_engine = None
    executor.dense_dwdp_manager = None
    verify_instance(
        executor,
        "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor",
        members=("model_engine", "dense_dwdp_manager"),
    )
    executor._reset_scheduler_failure_state()
    executor._disagg_coordinator = _recording_coordinator(calls)
    executor._flush_pending_transfer_responses = lambda **kwargs: calls.append(
        ("flush_pending_transfer_responses",)
    )
    # Moves buffers onto the next gather without a collective of its own.
    executor._merge_pending_transfer_responses = Mock()
    executor.kv_cache_transceiver = Mock()
    executor.async_transfer_manager = Mock()
    executor.async_transfer_manager.has_any_inflight_requests.return_value = False
    executor.async_transfer_manager.requests_in_transfer.return_value = {}
    executor.kv_connector_manager = None

    executor.device_id = 0
    profiler = MagicMock()
    profiler.__enter__.return_value = Mock()
    executor._profiler = Mock(return_value=profiler)
    executor.hang_detector = MagicMock()
    executor.enable_iter_perf_stats = False
    executor.enable_kv_cache_events = False
    executor.enable_attention_dp = False
    executor.is_benchmark_disagg = False
    executor.iter_counter = 0
    executor._resource_governor_enabled = False
    executor._is_kv_manager_v2 = False
    executor._mm_encoder_item_scheduling_enabled = False
    executor.enable_early_first_token_response = False
    executor.drafter = None
    executor.capturable_guided_decoder = None
    executor.previous_batch = None
    executor.active_requests = []
    executor.canceled_req_ids = []
    executor.waiting_queue = []
    executor.inflight_req_ids = set()
    executor.is_shutdown = False
    executor._intake_window = threading.Event()
    executor._intake_window_started = 0.0

    def fetch_new_requests():
        if fetch_new_requests.called:
            executor.is_shutdown = True
        fetch_new_requests.called = True
        return []

    fetch_new_requests.called = False
    executor._fetch_and_activate_new_requests = fetch_new_requests
    executor._schedule = Mock(return_value=(ScheduledRequests(), [], 0))
    executor._can_queue = Mock(return_value=(False, False))
    executor._check_benchmark_disagg_gate = Mock(return_value=(True, False))
    executor._sync_gen_only_benchmark_has_insufficient_kv = Mock(return_value=False)
    for name in (
        "_poll_encoder_steps",
        "_handle_control_request",
        "_pad_attention_dp_dummy_request",
        "_prefetch_for_context_requests",
        "_pad_empty_attention_dp_batch",
        "_terminate_requests",
        "_pause_requests",
        "_revert_unexecuted_alloc",
        "_finalize_adp_dummy_allocation",
        "_wait_for_model_engine_input_copy",
        "_enqueue_responses",
    ):
        setattr(executor, name, Mock())
    return executor


def _pp_executor(monkeypatch, calls: list, *, rank: int) -> PyExecutor:
    """Idle executor on a two-stage pipeline; rank 0 schedules, rank 1 receives
    the schedule from its predecessor and re-runs the scheduler locally."""
    executor = _idle_executor(monkeypatch, calls)
    executor.dist = Mock(
        rank=rank,
        pp_rank=rank,
        pp_size=2,
        tp_size=1,
        cp_size=1,
        world_size=2,
        is_first_pp_rank=rank == 0,
        is_last_pp_rank=rank == 1,
        next_pp_rank=1 - rank,
        prev_pp_rank=1 - rank,
    )
    executor.num_micro_batches = 1
    executor.micro_batches = [None]
    executor.send_handles = [None]
    executor.send_schedule_handles = [None]
    executor.send_expected_batch_num_handles = [None]
    executor.wait_on_pp_send_handles = Mock()
    executor.executed_batch_response_queue = queue.Queue()
    executor.unhandled_batch_counter = 0
    executor.pp_async_broadcast_sample_state = True
    executor._pp_rebalance_drain_iters = None
    executor._pending_recompute_pause_ids = set()
    executor._disagg_pp_termination_handler = None
    if rank != 0:
        empty_schedule = SerializableSchedulerOutput.from_scheduler_result(
            ScheduledRequests(), [], 0
        )
        # First recv is the schedule, second is the executed-batch count.
        executor.dist.recv_object = Mock(side_effect=[empty_schedule, 0])
        executor.scheduler = Mock()
        executor.scheduler.can_schedule.return_value = True
        executor.scheduler.take_lost_kv_requests.return_value = []
        executor.scheduler.schedule_request.return_value = SimpleNamespace(
            fitting_disagg_gen_init_requests=[], failed_requests=[]
        )
        executor.kv_cache_manager = Mock(spec=["prepare_expect_snapshot_points"])
    return executor


_SCHEDULE_HEAD = [
    ("handle_errors_synced",),
    ("start_deferred_gen_receives",),
    ("prepare_context_schedulable", []),
    ("poll_gen_transfers", "batch_full=None"),
    ("check_transfer_timeouts",),
    ("admit", []),
    ("align_gen_admission_across_cp", []),
    # No step is in flight in an idle iteration, so no receive is deferred.
    ("receive_gen_init", [], "defer=False"),
    ("poll_progress_when_idle", "batch_is_empty=True"),
]
# Non-PP loops flush at loop exit; the PP loop does not.
_SHUTDOWN_PASS = [("handle_errors_synced",), ("flush_pending_transfer_responses",)]
_PP_SHUTDOWN_PASS = [("handle_errors_synced",)]


def test_executor_loop_transcript(monkeypatch) -> None:
    """The timeout-consensus drain precedes the response flush in this loop."""
    calls = []
    executor = _idle_executor(monkeypatch, calls)
    executor.dist = Mock(tp_size=1, world_size=1)

    PyExecutor._executor_loop(executor)

    idle_pass = _SCHEDULE_HEAD + [
        ("handle_timeouts_synced",),
        ("check_transfer_timeouts", "only_with_context_sends=True"),
        ("flush_pending_transfer_responses",),
        ("pace_idle",),
    ]
    assert calls == idle_pass + _SHUTDOWN_PASS


def test_executor_loop_overlap_transcript(monkeypatch) -> None:
    """The overlap loop flushes responses before the timeout-consensus drain,
    the reverse of the non-overlap loop; each order is consistent across ranks
    on its own."""
    calls = []
    executor = _idle_executor(monkeypatch, calls)
    executor.dist = Mock(tp_size=1, world_size=1)

    PyExecutor._executor_loop_overlap(executor)

    idle_pass = _SCHEDULE_HEAD + [
        ("start_deferred_gen_receives", "wait_all=False"),
        ("flush_pending_transfer_responses",),
        ("handle_timeouts_synced",),
        ("check_transfer_timeouts", "only_with_context_sends=True"),
        ("pace_idle",),
    ]
    assert calls == idle_pass + _SHUTDOWN_PASS


def _deferred_close_executor(monkeypatch, calls: list) -> PyExecutor:
    """Idle overlap executor with kv_cache_config.defer_generation_only_release, recording the manager's
    deferred-close calls among the coordinator calls."""
    executor = _idle_executor(monkeypatch, calls)
    executor.dist = Mock(tp_size=1, world_size=1)
    executor._defer_generation_only_release = True
    executor.kv_cache_manager = SimpleNamespace(
        enable_deferred_close=lambda enabled: calls.append(("enable_deferred_close", enabled)),
        flush_deferred_closes=lambda: calls.append(("flush_deferred_closes",)),
    )
    return executor


def test_executor_loop_overlap_flushes_deferred_closes(monkeypatch) -> None:
    """The overlap loop turns the deferred close on before its first iteration. An idle iteration closes what
    earlier iterations left, then again once no request is active, and again after the timeout checks, so an idle
    server holds no deferred pages while its next fetch may block."""
    calls = []
    PyExecutor._executor_loop_overlap(_deferred_close_executor(monkeypatch, calls))

    idle_pass = _SCHEDULE_HEAD + [
        ("flush_deferred_closes",),
        ("start_deferred_gen_receives", "wait_all=False"),
        ("flush_pending_transfer_responses",),
        ("flush_deferred_closes",),
        ("handle_timeouts_synced",),
        ("check_transfer_timeouts", "only_with_context_sends=True"),
        ("flush_deferred_closes",),
        ("pace_idle",),
    ]
    assert calls == [("enable_deferred_close", True)] + idle_pass + _SHUTDOWN_PASS


def test_executor_loop_overlap_flushes_deferred_closes_on_a_retried_iteration(monkeypatch) -> None:
    """An iteration the benchmark gate retries skips the forward and the flushes after it, so it closes the
    deferred caches before it starts over."""
    calls = []
    executor = _deferred_close_executor(monkeypatch, calls)
    executor._check_benchmark_disagg_gate = Mock(return_value=(True, True))
    executor._release_unused_connector_reservations = Mock()

    PyExecutor._executor_loop_overlap(executor)

    retried_pass = _SCHEDULE_HEAD + [
        ("flush_pending_transfer_responses",),
        ("flush_deferred_closes",),
    ]
    assert calls == [("enable_deferred_close", True)] + retried_pass + _SHUTDOWN_PASS


@pytest.mark.parametrize("defer", [False, True], ids=["release_now", "defer_release"])
def test_kv_pool_rebalance_flushes_deferred_closes_before_adjust(defer: bool) -> None:
    """adjust() moves pages, so a deferred close must not hold any: the rebalance closes them before it suspends
    the active requests and adjusts."""
    executor = object.__new__(PyExecutor)
    executor.model_engine = None
    executor.dense_dwdp_manager = None
    verify_instance(
        executor,
        "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor",
        members=("model_engine", "dense_dwdp_manager"),
    )
    executor._reset_scheduler_failure_state()
    executor._defer_generation_only_release = defer
    manager = Mock()
    manager.is_request_active.return_value = True
    executor.kv_cache_manager = manager
    executor.active_requests = [SimpleNamespace(py_request_id=3)]
    executor._suspend_padding_dummies_for_rebalance = Mock(return_value=[])
    executor._resume_padding_dummies_after_rebalance = Mock()
    executor._read_kv_cache_capacity = Mock(return_value=0)

    PyExecutor._rebalance_kv_pools_now(executor)

    names = [name for name, _, _ in manager.mock_calls]
    head = ["is_request_active", "suspend_request", "impl.adjust", "resume_request"]
    assert names == (["flush_deferred_closes"] if defer else []) + head


def test_executor_loop_publishes_kv_events_after_the_flush_on_every_pass(monkeypatch) -> None:
    """Publishing KV-cache events is an attention-DP allgather, so idle passes
    enter it too; it follows the response flush, which terminates requests
    finished without a batch, so their events go out in the same pass."""
    calls = []
    executor = _idle_executor(monkeypatch, calls)
    executor.dist = Mock(tp_size=1, world_size=1)
    executor.enable_kv_cache_events = True
    executor._add_kv_cache_events = lambda: calls.append(("add_kv_cache_events",))

    PyExecutor._executor_loop(executor)

    idle_pass = _SCHEDULE_HEAD + [
        ("handle_timeouts_synced",),
        ("check_transfer_timeouts", "only_with_context_sends=True"),
        ("flush_pending_transfer_responses",),
        ("add_kv_cache_events",),
        ("pace_idle",),
    ]
    assert calls == idle_pass + _SHUTDOWN_PASS


@pytest.mark.parametrize("previous_batch", ["absent", "deferred"])
def test_overlap_close_out_stats_wait_for_a_deferred_previous_batch(
    monkeypatch, previous_batch: str
) -> None:
    """Under attention DP a rank defers its previous batch while a peer cannot
    queue. Close-outs are then recorded by that batch's record: a record of
    this iteration queued first would make the stats fanout drop the peers'
    payloads for the deferred iteration."""
    calls = []
    executor = _idle_executor(monkeypatch, calls)
    executor.enable_attention_dp = True
    executor.dist = Mock(rank=0, tp_size=2, world_size=2)
    executor.model_engine = SimpleNamespace(
        attn_metadata=None, kv_cache_dtype_byte_size=None, is_spec_decode=False
    )
    executor.enable_kv_pool_rebalance = False
    executor.speculation_gate = None
    executor.use_spec_decode = False
    executor._pause_recompute_paused_requests = Mock()
    executor.enable_iter_perf_stats = True
    iter_stats = object()
    executor._init_iter_stats_if_sampled = Mock(return_value=iter_stats)
    executor._flush_iter_stats_synced = Mock()
    executor._process_close_out_iter_stats = lambda stats, _start_time: calls.append(
        ("process_close_out_iter_stats", stats)
    )
    executor._maybe_emit_quiescent_stats = Mock()
    deferred = previous_batch == "deferred"
    if deferred:
        executor.previous_batch = BatchState(
            scheduled_requests=ScheduledRequests(), sample_state=Mock()
        )
    executor._can_queue.return_value = (False, deferred)

    PyExecutor._executor_loop_overlap(executor)

    recorded = [call for call in calls if call[0] == "process_close_out_iter_stats"]
    assert recorded == ([] if deferred else [("process_close_out_iter_stats", iter_stats)])


@pytest.mark.parametrize(
    "states",
    [("absent", "processed"), ("processed", "deferred"), ("deferred", "absent")],
    ids=["absent-processed", "processed-deferred", "deferred-absent"],
)
def test_overlap_kv_events_keep_adp_collectives_aligned(
    monkeypatch, states: tuple[str, str]
) -> None:
    """Buffered V2 events occupy the same collective slot despite rank-local batch state."""

    def make_previous_batch() -> BatchState:
        return BatchState(
            scheduled_requests=ScheduledRequests(), sample_state=Mock(nonfinite_requests=[])
        )

    def make_cache_manager(rank: int, gather: Callable[[list], list]) -> KVCacheManagerV2:
        manager = object.__new__(KVCacheManagerV2)
        manager.is_estimating_kv_cache = False
        manager.kv_connector_manager = None
        verify_instance(
            manager,
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2",
            members=("is_estimating_kv_cache", "kv_connector_manager"),
        )
        manager.event_manager = KVCacheEventManager(
            max_kv_event_entries=8, attention_dp_rank=rank, attention_dp_gather=gather
        )
        return manager

    transcripts = []
    for rank, state in enumerate(states):
        calls = []
        gathered_events = []

        def gather(local_events: list) -> list:
            calls.append(("kv_event_allgather",))
            gathered_events.append(list(local_events))
            return [local_events, []] if rank == 0 else [[], local_events]

        manager = make_cache_manager(rank, gather)
        executor = _idle_executor(monkeypatch, calls)
        executor.enable_attention_dp = True
        executor.enable_kv_cache_events = True
        executor._is_kv_manager_v2 = True
        executor.kv_cache_manager = manager
        executor.model_engine = SimpleNamespace(
            attn_metadata=None, kv_cache_dtype_byte_size=None, is_spec_decode=False
        )
        executor.enable_kv_pool_rebalance = False
        executor.dist = Mock(rank=rank, tp_size=2, world_size=2)
        executor.speculation_gate = None
        executor.use_spec_decode = False
        executor._pause_recompute_paused_requests = Mock()
        executor._commit_kv_cache_stats = Mock()
        executor._update_requests = Mock()
        executor._send_kv_async = Mock()
        executor._handle_canceled_requests = Mock()
        executor.perf_manager = Mock()
        executor.resource_manager = Mock()
        executor.resource_manager.resource_managers = {
            ResourceManagerType.KV_CACHE_MANAGER: manager
        }
        executor._enqueue_responses = lambda responses: calls.append(("enqueue_responses",))

        def handle_responses(*, emit_first_iter: bool, include_latest_logits: bool = False) -> list:
            executor._enqueue_responses([])
            return []

        def update_generation_resources(*args) -> None:
            calls.append(("update_generation_resources",))
            manager.event_manager.add_created_event([1])

        def update_resources(*args, skip_kv_cache_manager: bool) -> None:
            assert skip_kv_cache_manager is True
            calls.append(("update_resources",))

        manager.update_resources = Mock(side_effect=update_generation_resources)
        executor._handle_responses = handle_responses
        executor.resource_manager.update_resources.side_effect = update_resources
        if state != "absent":
            executor.previous_batch = make_previous_batch()
        # A locally ready rank defers its previous batch while a peer cannot queue.
        executor._can_queue.return_value = (False, state == "deferred")

        PyExecutor._executor_loop_overlap(executor)

        assert calls[-len(_SHUTDOWN_PASS) :] == _SHUTDOWN_PASS
        iteration_calls = calls[: -len(_SHUTDOWN_PASS)]
        assert len(gathered_events) == 1
        assert len(gathered_events[0]) == (1 if state == "processed" else 0)
        if state == "processed":
            manager.update_resources.assert_called_once()
            assert iteration_calls.index(("update_generation_resources",)) < iteration_calls.index(
                ("enqueue_responses",)
            )
            assert iteration_calls.index(("enqueue_responses",)) < iteration_calls.index(
                ("update_resources",)
            )
            assert iteration_calls.index(("update_resources",)) < iteration_calls.index(
                ("kv_event_allgather",)
            )
            executor._update_requests.assert_called_once()
        else:
            manager.update_resources.assert_not_called()
            executor._update_requests.assert_not_called()
            executor.resource_manager.update_resources.assert_not_called()

        collective_names = _COLLECTIVE_SENSITIVE | {"enqueue_responses", "kv_event_allgather"}
        # receive_gen_init's defer follows the rank's step in flight; with nothing admitted
        # it makes no collective call either way.
        transcript = [
            tuple(arg for arg in call if not str(arg).startswith("defer="))
            for call in iteration_calls
            if call[0] in collective_names
        ]
        assert transcript[-4:] == [
            ("flush_pending_transfer_responses",),
            ("enqueue_responses",),
            ("kv_event_allgather",),
            ("handle_timeouts_synced",),
        ]
        transcripts.append(transcript)

    assert transcripts[0] == transcripts[1]


@pytest.mark.parametrize(
    "loop",
    [PyExecutor._executor_loop, PyExecutor._executor_loop_overlap],
    ids=["executor_loop", "executor_loop_overlap"],
)
@pytest.mark.parametrize("sweep", [False, True], ids=["single_fill", "sweep"])
def test_insufficient_kv_fails_the_fill_in_both_loops(monkeypatch, loop, sweep) -> None:
    """A sweep must complete another fetch after it reports the capacity errors."""
    calls = []
    executor = _idle_executor(monkeypatch, calls)
    executor.dist = Mock(tp_size=1, world_size=1)
    executor.active_requests = [Mock(), Mock()]
    executor._benchmark_sweep = sweep
    executor.benchmark_req_queues_size = 2  # quoted in the error message
    executor._sync_gen_only_benchmark_has_insufficient_kv = Mock(return_value=True)

    def fail_requests(error_msg, *, requests, charge_budget):
        calls.append(("fail_requests", len(requests), charge_budget))
        executor.active_requests = []

    executor._handle_errors = fail_requests

    loop(executor)

    failed_fill = _SCHEDULE_HEAD + [("fail_requests", 2, not sweep)]
    if sweep:
        assert calls[: len(failed_fill)] == failed_fill
        assert ("flush_pending_transfer_responses",) in calls[
            len(failed_fill) : -len(_SHUTDOWN_PASS)
        ]
        assert calls[-len(_SHUTDOWN_PASS) :] == _SHUTDOWN_PASS
        executor._check_benchmark_disagg_gate.assert_called_once()
        batch, _ = executor._check_benchmark_disagg_gate.call_args.args
        assert batch.batch_size == 0
        assert executor.is_shutdown  # the test fetch requests shutdown on its second call
    else:
        assert calls == failed_fill + [("flush_pending_transfer_responses",)]
        executor._check_benchmark_disagg_gate.assert_not_called()
    assert executor._event_loop_completed


def test_executor_loop_pp_transcript_on_first_rank(monkeypatch) -> None:
    """The PP loop admits inside schedule propagation and checks transfer
    timeouts only on the retry and executed-batch paths. Responses are flushed
    from executed-batch handling or, when no batch executed, from the idle
    iteration, so buffered responses do not wait for the next executed batch."""
    calls = []
    PyExecutor._executor_loop_pp(_pp_executor(monkeypatch, calls, rank=0))

    assert (
        calls
        == [
            ("handle_errors_synced",),
            ("prepare_context_schedulable", []),
            ("poll_gen_transfers",),
            ("admit", []),
            ("receive_gen_init", []),
            ("poll_progress_when_idle", "batch_is_empty=True"),
            ("flush_pending_transfer_responses",),
            ("pace_idle",),
        ]
        + _PP_SHUTDOWN_PASS
    )


def test_executor_loop_pp_transcript_on_non_first_rank(monkeypatch) -> None:
    """A non-first rank does not admit; it reverts KV for candidates its local
    scheduler picked but the first rank did not admit."""
    calls = []
    PyExecutor._executor_loop_pp(_pp_executor(monkeypatch, calls, rank=1))

    assert (
        calls
        == [
            ("handle_errors_synced",),
            ("prepare_context_schedulable", []),
            ("poll_gen_transfers",),
            ("revert_deferred_gen_init", [], []),
            ("receive_gen_init", []),
            ("poll_progress_when_idle", "batch_is_empty=True"),
            ("flush_pending_transfer_responses",),
            ("pace_idle",),
        ]
        + _PP_SHUTDOWN_PASS
    )


def test_pp_ranks_issue_the_same_collective_sensitive_calls(monkeypatch) -> None:
    """First and non-first PP ranks take different local paths, but every
    collective-sensitive boundary must be reached the same number of times in
    the same order or the consensus inside it deadlocks."""
    assert _COLLECTIVE_COORDINATOR_CALLS <= set(_entry_points())
    first, other = [], []
    PyExecutor._executor_loop_pp(_pp_executor(monkeypatch, first, rank=0))
    PyExecutor._executor_loop_pp(_pp_executor(monkeypatch, other, rank=1))

    assert _collective_calls(first) == _collective_calls(other)
    assert _collective_calls(first)  # the comparison is not vacuous


# -- timeout-consensus collective under attention DP -------------------------


def _adp_executor(monkeypatch, calls: list, *, rank: int, transceiver) -> PyExecutor:
    """Idle executor on a two-rank ADP group with the coordinator the executor
    would really build: the no-op one without a transceiver, otherwise a real
    one running against a quiet transceiver."""
    executor = _idle_executor(monkeypatch, calls)
    executor.enable_attention_dp = True
    executor.dist = Mock(rank=rank, tp_size=2, cp_size=1, world_size=2)
    executor.dist.tp_allgather_int64.return_value = Mock(any=lambda: False)
    # The real error vote iterates the gathered votes; echo this rank's twice.
    executor.dist.tp_allgather.side_effect = lambda obj: [obj, obj]
    executor.kv_cache_transceiver = transceiver
    del executor._disagg_coordinator
    if transceiver is not None:
        executor._disagg_coordinator = DisaggTransferCoordinator(
            transceiver=transceiver,
            transfer_manager=executor.async_transfer_manager,
            kv_cache_manager=None,
            dist=executor.dist,
            effects=PyExecutorEffects(executor),
            registry=PyExecutorRequestRegistry(executor),
            enable_attention_dp=True,
        )
    return executor


def _quiet_transceiver() -> Mock:
    transceiver = Mock()
    transceiver.kv_transfer_timeout_ms = None
    transceiver.supports_inflight_request_cancellation.return_value = False
    transceiver.check_gen_transfer_status.return_value = GenTransferStatus([], [], [])
    transceiver.check_context_transfer_status.return_value = CtxTransferStatus([], [])
    return transceiver


def test_adp_ranks_without_a_transceiver_skip_the_timeout_consensus_symmetrically(
    monkeypatch,
) -> None:
    """Intentional behavior change of the coordinator extraction: with the
    transceiver disabled, no rank enters the per-iteration timeout-consensus
    allgather. Transceiver enablement is rank-uniform within a collective
    group (both ranks build the no-op coordinator here), so the skip is
    symmetric, and the iteration still reaches its other ADP boundary."""
    transcripts = []
    for rank in (0, 1):
        calls = []
        executor = _adp_executor(monkeypatch, calls, rank=rank, transceiver=None)
        PyExecutor._executor_loop(executor)
        assert isinstance(executor.disagg, NoopDisaggCoordinator)
        executor.dist.tp_allgather_int64.assert_not_called()
        transcripts.append(calls)

    assert transcripts[0] == transcripts[1]
    assert ("flush_pending_transfer_responses",) in transcripts[0]


def test_adp_ranks_with_a_transceiver_still_vote_on_timeouts_once_per_iteration(
    monkeypatch,
) -> None:
    """The enabled-disagg path is unchanged: every rank enters the timeout
    consensus exactly once per completed iteration, before the response flush."""
    for rank in (0, 1):
        calls = []
        executor = _adp_executor(monkeypatch, calls, rank=rank, transceiver=_quiet_transceiver())
        PyExecutor._executor_loop(executor)

        executor.dist.tp_allgather_int64.assert_called_once_with([False])
        assert ("flush_pending_transfer_responses",) in calls


def test_pp_receiving_rank_removes_propagated_rejection_and_preserves_sibling(
    monkeypatch,
) -> None:
    """Receiving PP ranks deserialize the scheduling rank's rejected_requests via
    SerializableSchedulerOutput, remove only the rejected request from active_requests
    through _handle_errors, and keep its scheduled sibling active."""
    import pickle

    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig

    calls: list = []
    receiver = _pp_executor(monkeypatch, calls, rank=1)
    receiver._fatal_error = None
    receiver.gather_all_responses = False
    receiver._pending_transfer_responses = []
    receiver._pending_response_terminations = []
    receiver._terminate_request = Mock()
    receiver._transfer_owns_request_blocks = Mock(return_value=False)

    oversized = LlmRequest(
        request_id=20,
        max_new_tokens=1,
        input_tokens=list(range(81)),
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )
    sibling = LlmRequest(
        request_id=10,
        max_new_tokens=1,
        input_tokens=list(range(16)),
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )
    receiver.active_requests = [sibling, oversized]

    sender_batch = ScheduledRequests()
    sender_batch.context_requests_last_chunk = [sibling]
    sender_batch.rejected_requests = [(oversized, "oversized prompt")]
    wire = pickle.loads(
        pickle.dumps(SerializableSchedulerOutput.from_scheduler_result(sender_batch, [], 1))
    )

    class _StopNextIter(RuntimeError):
        pass

    receiver.dist.recv_object = Mock(side_effect=[wire, 0, _StopNextIter()])

    with pytest.raises(_StopNextIter):
        PyExecutor._executor_loop_pp(receiver)

    assert [req.request_id for req in receiver.active_requests] == [10]
    receiver._terminate_request.assert_called_once_with(oversized)
    receiver.scheduler.take_lost_kv_requests.assert_called_once()


def test_pp_receiving_rank_raises_on_local_rejection_of_scheduled_request(
    monkeypatch,
) -> None:
    import pickle

    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig

    calls: list = []
    receiver = _pp_executor(monkeypatch, calls, rank=1)
    sibling = LlmRequest(
        request_id=10,
        max_new_tokens=1,
        input_tokens=list(range(16)),
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )
    receiver.active_requests = [sibling]
    sender_batch = ScheduledRequests()
    sender_batch.context_requests_last_chunk = [sibling]
    wire = pickle.loads(
        pickle.dumps(SerializableSchedulerOutput.from_scheduler_result(sender_batch, [], 1))
    )
    receiver.dist.recv_object = Mock(side_effect=[wire, 0])
    receiver.scheduler.take_lost_kv_requests.return_value = [(sibling, "diverged rejection")]

    with pytest.raises(RuntimeError, match="rejected request 10"):
        PyExecutor._executor_loop_pp(receiver)
